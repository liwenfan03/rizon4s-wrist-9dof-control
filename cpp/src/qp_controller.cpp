#include "armctrl/qp_controller.hpp"

#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

#include <Eigen/Eigenvalues>

#include "api.h"     // DAQP
#include "utils.h"   // DAQP: daqp_update_ldp

namespace armctrl {

// DAQP 的问题数据和 workspace（构造时分配一次，update 里只改数值）。
// 一般约束的行 = [mineq 行不等式（0 或 1：barrier）; meq 行等式（0 或 6：J）]，和 qpsolvers 的顺序一样
struct QpController::Daqp {
  static constexpr int kMaxRows = 7;
  static constexpr int kMaxM = NJ + kMaxRows;
  Eigen::Matrix<double, NJ, NJ, Eigen::RowMajor> H;          // DAQP 读行优先的 H
  Eigen::Matrix<double, kMaxRows, NJ, Eigen::RowMajor> A;    // 一般约束（只有第 2 个 QP 用）
  Vec9 f, x;
  double bu[kMaxM], bl[kMaxM], lam[kMaxM];
  int sense[kMaxM];
  int mineq, meq;
  DAQPProblem prob;
  DAQPSettings settings;
  DAQPWorkspace work;
  bool ready = false;

  // 和 daqp_quadprog（Python 每次调用的路径）相同的更新掩码
  static constexpr int kMask = DAQP_UPDATE_Rinv | DAQP_UPDATE_M | DAQP_UPDATE_v | DAQP_UPDATE_d |
                               DAQP_UPDATE_sense | DAQP_UPDATE_unconstrained | DAQP_UPDATE_eliminate;

  Daqp(int mineq_, int meq_) : mineq(mineq_), meq(meq_) {
    H.setIdentity();
    A.setZero();
    for (int i = 0; i < kMaxRows; ++i) A(i, i) = 1.0;   // setup 时别给全零行
    f.setZero();
    x.setZero();
    for (int i = 0; i < kMaxM; ++i) {
      bu[i] = 1.0;
      bl[i] = -1.0;
      lam[i] = 0.0;
      sense[i] = 0;                // 0 = 普通不等式（qpsolvers 也是这样传的）
    }
    for (int i = NJ; i < NJ + mineq; ++i) {   // 不等式 G x ≤ h = qpsolvers 的写法：bupper = h，blower = −1e30
      bu[i] = 0.0;
      bl[i] = -1e30;
    }
    for (int i = NJ + mineq; i < NJ + mineq + meq; ++i) {   // 等式：bupper = b，blower = −1e30，sense = 5
      bu[i] = 0.0;
      bl[i] = -1e30;
      sense[i] = 5;
    }
    std::memset(&prob, 0, sizeof(prob));
    prob.n = NJ;
    prob.m = NJ + mineq + meq;
    prob.ms = NJ;          // 前 NJ 行是 simple bounds
    prob.H = H.data();
    prob.f = f.data();
    prob.A = (mineq + meq) ? A.data() : nullptr;   // 行优先，只读前 mineq + meq 行
    prob.bupper = bu;
    prob.blower = bl;
    prob.sense = sense;    // DAQP 每次 update 时复制到自己的 workspace，不会改这里
    prob.break_points = nullptr;
    prob.nh = 0;
    prob.problem_type = 0;
    daqp_default_settings(&settings);
    std::memset(&work, 0, sizeof(work));
    work.settings = &settings;
    if (setup_daqp_main(&prob, &work, nullptr, DAQP_UPDATE_unconstrained | DAQP_UPDATE_eliminate) < 0) {
      work.settings = nullptr;
      throw std::runtime_error("DAQP setup 失败");
    }
    ready = true;
  }
  ~Daqp() {
    if (!ready) return;
    work.settings = nullptr;   // settings 是成员，不让 DAQP free 它
    free_daqp_workspace(&work);
    free_daqp_ldp(&work);
  }
  Daqp(const Daqp&) = delete;
  Daqp& operator=(const Daqp&) = delete;

  void set_bounds(const Vec9& lb, const Vec9& ub) noexcept {
    for (int i = 0; i < NJ; ++i) {
      bl[i] = lb[i];
      bu[i] = ub[i];
    }
  }

  // 冷启动求解（每次都从空 working set 开始，和一次性的 daqp_quadprog 一样）。返回 exitflag
  int solve(int& iters) noexcept {
    reset_daqp_workspace(&work);
    int flag = daqp_update_ldp(kMask, &work, &prob);
    if (flag < 0) {
      iters = 0;
      return flag;
    }
    DAQPResult res;
    std::memset(&res, 0, sizeof(res));
    res.x = x.data();
    res.lam = lam;
    daqp_solve(&res, &work);
    iters = res.iter;
    return res.exitflag;
  }
};

ParamMap QpController::defaults() {
  ParamMap p = base_defaults();
  p["w_post"] = 0.0;        // 旧的加权 posture（会和 TCP task 抢，默认关）
  p["T_brake"] = 0.2;       // s，限位刹车时间常数
  p["a_max_arm"] = 20.0;    // 关节加速度上限 rad/s²
  p["a_max_wrist"] = 60.0;
  p["vsoft_lo"] = 0.6;      // soft velocity limit：|dq|/vmax 超过这个开始加大 cost weight
  p["vsoft_hi"] = 0.95;
  p["vsoft_gain"] = 20.0;   // 到 vsoft_hi 时 cost weight × 这个
  p["null"] = 1.0;          // 1 = 解第 2 个 QP（null-space task）
  p["k_null_post"] = 0.5;   // 1/s，null-space posture
  p["post_wrist"] = 1.0;    // wrist 的 posture 系数
  p["k_lim"] = 1.0;         // 1/s，joint-limit avoidance 强度
  p["lim_act"] = 0.5;       // 离中心超过半行程的这个比例才开始推
  p["lim_weight"] = 50.0;   // 靠近限位时第 2 个 QP 里的 cost weight 最多 × (1 + lim_weight)
  p["T_smooth"] = 0.05;     // s，null-space 运动的平滑时间常数
  p["lam_max"] = 0.1;       // 自适应阻尼（和 DLS 同名同规则；0 = 关）
  p["sigma_eps"] = 0.05;
  p["man_alpha"] = 0.0;     // 1/s，manipulability barrier（0 = 关）
  p["man_ratio"] = 0.5;     // ℓ_min = ℓ(home) + log(man_ratio)
  p["k_man"] = 0.0;         // null-space 里 +k_man·∇ℓ（0 = 关）
  p["rest_pitch"] = 0.0;    // deg，posture 目标里 J8 的角度
  return p;
}

QpController::QpController(const std::string& model_path, const std::string& tcp_site, const ParamMap& params,
                           double dt)
    : IKController(model_path, tcp_site, params, defaults(), dt) {
  w_post_ = param("w_post");
  T_brake_ = param("T_brake");
  const double a_arm = param("a_max_arm"), a_wrist = param("a_max_wrist");
  amax_ << a_arm, a_arm, a_arm, a_arm, a_arm, a_arm, a_arm, a_wrist, a_wrist;
  vsoft_lo_ = param("vsoft_lo");
  vsoft_hi_ = param("vsoft_hi");
  vsoft_gain_ = param("vsoft_gain");
  null_ = param("null") > 0;
  k_null_post_ = param("k_null_post");
  k_lim_ = param("k_lim");
  lim_act_ = param("lim_act");
  lim_weight_ = param("lim_weight");
  T_smooth_ = param("T_smooth");
  const double pw = param("post_wrist");
  post_mask_ << 1, 1, 1, 1, 1, 1, 1, pw, pw;
  q_mid_ = (q_lo_ + q_hi_) / 2;      // IK 的 joint limit（wrist 已经按 wrist_lim_* 收窄）
  q_half_ = (q_hi_ - q_lo_) / 2;
  lam_max_ = param("lam_max");
  sigma_eps_ = param("sigma_eps");
  man_alpha_ = param("man_alpha");
  k_man_ = param("k_man");
  q_post_ = q_rest_;
  q_post_[7] = param("rest_pitch") * M_PI / 180.0;
  W_man_ = Wq_.cwiseInverse();
  Mat69 J0;
  jacobian(q_rest_, J0);
  double ell0, s0;
  Vec9 g0;
  manipulability(J0, ell0, s0, g0);
  ell_min_ = ell0 + std::log(param("man_ratio"));
  sing_ = lam_max_ > 0 || man_alpha_ > 0 || k_man_ != 0;
  sigma_min_ = ell_ = std::numeric_limits<double>::quiet_NaN();
  lam2_ = bp_.lam * bp_.lam;
  qp_ = std::make_unique<Daqp>(0, 0);
  qp_null_ = std::make_unique<Daqp>(0, 6);
  qp_bar_ = std::make_unique<Daqp>(1, 6);
}

// = qp.py 的 manipulability()。M = J W Jᵀ 的特征分解给出 ℓ、σ_min 和 M⁻¹；∇ℓ_i = z_i·S_i + a_i·T_i，
// S_i = Σ_{j≥i} (a_j × g_j + z_j × h_j)，T_i = Σ_{j<i} g_j × z_j，[g; h] = G = M⁻¹ J W 的列
void QpController::manipulability(const Mat69& J, double& ell, double& sigma_min, Vec9& grad) const noexcept {
  const Mat69 JW = J * W_man_.asDiagonal();
  const Mat6 M = JW * J.transpose();
  const Eigen::SelfAdjointEigenSolver<Mat6> es(M);           // 固定大小：不分配堆内存
  const Vec6 ev = es.eigenvalues().cwiseMax(1e-300);         // 升序
  const Mat6& V = es.eigenvectors();
  const Mat69 G = (V * ev.cwiseInverse().asDiagonal() * V.transpose()) * JW;
  ell = 0.5 * ev.array().log().sum();
  sigma_min = std::sqrt(ev[0]);
  Eigen::Matrix<double, 3, NJ> S;
  Vec3 acc = Vec3::Zero();
  for (int j = NJ - 1; j >= 0; --j) {
    acc += Vec3(J.col(j).head<3>()).cross(Vec3(G.col(j).head<3>())) +
           Vec3(J.col(j).tail<3>()).cross(Vec3(G.col(j).tail<3>()));
    S.col(j) = acc;
  }
  acc.setZero();
  for (int i = 0; i < NJ; ++i) {
    const Vec3 a = J.col(i).head<3>(), z = J.col(i).tail<3>();
    grad[i] = z.dot(S.col(i)) + a.dot(acc);
    acc += Vec3(G.col(i).head<3>()).cross(z);
  }
}

QpController::~QpController() = default;

void QpController::solve(const Mat69& J, const Vec6& v, const Vec9& q, Vec9& dq) noexcept {
  const BaseParams& p = bp_;
  Daqp& s = *qp_;

  // = soft_weights()：Wq × soft velocity limit 系数（用上一个 tick 的关节速度）
  Vec9 Wq;
  const double span = std::max(vsoft_hi_ - vsoft_lo_, 1e-6);
  for (int i = 0; i < NJ; ++i) {
    double r = std::abs(dq_prev()[i]) / vmax_[i];
    double t = std::min(std::max((r - vsoft_lo_) / span, 0.0), 1.0);
    t = t * t * (3 - 2 * t);
    Wq[i] = Wq_[i] * (1 + (vsoft_gain_ - 1) * t);
  }

  // 奇异处理要的 ℓ、σ_min、∇ℓ（都关掉时不算）+ 自适应阻尼
  double lam2 = p.lam * p.lam, ell = 0.0, smin = 0.0;
  Vec9 grad = Vec9::Zero();
  if (sing_) {
    manipulability(J, ell, smin, grad);
    ell_ = ell;
    sigma_min_ = smin;
    if (smin < sigma_eps_) {
      const double r = smin / sigma_eps_;
      lam2 += (1 - r * r) * (lam_max_ * lam_max_);
    }
  }
  lam2_ = lam2;

  // 第 1 个 QP：P = Jᵀ Wx J + λ² Wq + w_post I ；c = −(Jᵀ Wx v + w_post k_post (q_post − q))
  Mat9 P = J.transpose() * (Wx_.asDiagonal() * J);
  P.diagonal() += lam2 * Wq;
  P.diagonal().array() += w_post_;
  const Vec9 c = -(J.transpose() * Wx_.cwiseProduct(v) + (w_post_ * p.k_post) * (q_post_ - q));

  // = bounds()：位置刹车 ∩ 速度 ∩ 加速度；加速度和位置/速度冲突时让位
  const Vec9 lb_pv = ((q_lo_m_ - q) / T_brake_).cwiseMax(-vmax_);
  const Vec9 ub_pv = ((q_hi_m_ - q) / T_brake_).cwiseMin(vmax_);
  Vec9 lb = lb_pv.cwiseMax(dq_prev() - amax_ * dt_);
  Vec9 ub = ub_pv.cwiseMin(dq_prev() + amax_ * dt_);
  for (int i = 0; i < NJ; ++i) {
    if (lb[i] > ub[i]) {
      lb[i] = lb_pv[i];
      ub[i] = ub_pv[i];
    }
  }

  s.H = P;
  s.f = c;
  s.set_bounds(lb, ub);
  exitflag_ = s.solve(iters_);
  if (exitflag_ > 0) {
    dq = s.x;
  } else {   // 理论上不会发生（只有盒约束，总是可行）；兜底用无约束解再裁剪
    ++n_fail_;
    llt_.compute(P);
    dq = llt_.solve(-c).cwiseMax(lb).cwiseMin(ub);
  }
  if (!null_) return;

  // 第 2 个 QP：null-space task（= null_target()），J·dq 固定为第 1 个 QP 的结果
  Vec9 dq_null, Wn;
  for (int i = 0; i < NJ; ++i) {
    const double u = (q[i] - q_mid_[i]) / q_half_[i];
    const double a = std::min(std::max((std::abs(u) - lim_act_) / (1 - lim_act_), 0.0), 1.0);
    const double sgn = (u > 0) - (u < 0);
    dq_null[i] = k_null_post_ * post_mask_[i] * (q_post_[i] - q[i]) - sgn * q_half_[i] * a * a * k_lim_;
    Wn[i] = Wq[i] * (1 + lim_weight_ * a * a);
  }
  Vec9 Mii;
  mass_diag(Mii);
  const Vec9 Asm = (T_smooth_ / dt_) * Mii / Mii.maxCoeff();
  if (k_man_ != 0) dq_null += k_man_ * grad;
  const bool bar = man_alpha_ > 0;
  Daqp& z = bar ? *qp_bar_ : *qp_null_;
  const int r0 = bar ? 1 : 0;
  z.H.setZero();
  z.H.diagonal() = Wn + Asm;
  z.f = -(Wn.cwiseProduct(dq_null) + Asm.cwiseProduct(dq_prev()));
  if (bar) {   // −∇ℓᵀdq ≤ max(−∇ℓᵀdq₁, α(ℓ − ℓ_min))：dq₁ 总是可行
    z.A.row(0) = -grad.transpose();
    z.bu[NJ] = std::max(-grad.dot(dq), man_alpha_ * (ell - ell_min_));
  }
  z.A.middleRows<6>(r0) = J;
  const Vec6 b = J * dq;
  for (int i = 0; i < 6; ++i) z.bu[NJ + r0 + i] = b[i];
  z.set_bounds(lb, ub);
  int it = 0;
  if (z.solve(it) > 0) {
    dq = z.x;
  } else {
    ++n_fail_null_;
  }
}

}  // namespace armctrl
