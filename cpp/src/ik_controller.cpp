#include "armctrl/ik_controller.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>

#include <mujoco/mujoco.h>

namespace armctrl {

namespace {

using Clock = std::chrono::steady_clock;
using RowMat3 = Eigen::Matrix<double, 3, 3, Eigen::RowMajor>;

bool ends_with(const std::string& s, const std::string& suffix) {
  return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

// = common.rot_error：world 系下把 R 转到 R_target 的旋转向量 log(R_target·Rᵀ)，最短路径。
// 用和 Python 完全相同的 MuJoCo 函数（mju_mat2Quat / mulQuat / quat2Vel）。
Vec3 rot_error(const Mat3& R_target, const double* R_rowmajor) {
  const RowMat3 Rt = R_target;
  double qt[4], qc[4], qe[4], w[3];
  mju_mat2Quat(qt, Rt.data());
  mju_mat2Quat(qc, R_rowmajor);
  mju_negQuat(qc, qc);
  mju_mulQuat(qe, qt, qc);
  if (qe[0] < 0) {
    for (double& c : qe) c = -c;
  }
  mju_quat2Vel(w, qe, 1.0);
  return Vec3(w[0], w[1], w[2]);
}

// = IKController._feedback：K·e，大小不超过 v_max，也不超过 sqrt(a_max·|e|)
Vec3 feedback(const Vec3& e, double K, double v_max, double a_max) {
  const double n = e.norm();
  if (n < 1e-12) return Vec3::Zero();
  return e * (std::min({K * n, v_max, std::sqrt(a_max * n)}) / n);
}

}  // namespace

const char* mujoco_version() { return mj_versionString(); }

ParamMap IKController::base_defaults() {
  return {
      {"K_pos", 20.0}, {"K_ori", 20.0},      // 1/s，任务误差增益
      {"v_max", 0.5},  {"w_max", 3.0},       // TCP 速度限幅 m/s、rad/s
      {"a_max", 4.0},  {"alpha_max", 30.0},  // TCP 加速度限幅 m/s²、rad/s²
      {"w_pos", 1.0},  {"w_ori", 0.1},       // 任务权重 W_x
      {"w_wrist", 1.0},                      // 关节代价 W_q：wrist 相对 arm
      {"lam", 0.02},                         // 阻尼 λ
      {"k_post", 1.0},                       // 1/s，posture 增益
      {"margin", 0.05},                      // rad，限位安全余量
      {"wrist_lim_pitch", 80.0},             // deg，IK 用的 J8 joint limit ±（硬件 ±90°）
      {"wrist_lim_roll", 170.0},             // deg，IK 用的 J9 joint limit ±（硬件 ±180°）
  };
}

IKController::IKController(const std::string& model_path, const std::string& tcp_site, const ParamMap& params,
                           const ParamMap& defaults, double dt)
    : dt_(dt) {
  if (mj_version() != mjVERSION_HEADER) {
    throw std::runtime_error("MuJoCo 头文件版本 " + std::to_string(mjVERSION_HEADER) + " 和库版本 " +
                             std::to_string(mj_version()) + " 不一致");
  }
  char err[1024] = "";
  m_ = ends_with(model_path, ".mjb") ? mj_loadModel(model_path.c_str(), nullptr)
                                     : mj_loadXML(model_path.c_str(), nullptr, err, sizeof(err));
  if (!m_) throw std::runtime_error("加载模型失败 " + model_path + ": " + err);
  if (m_->nq != NJ || m_->nv != NJ || m_->njnt != NJ) {
    mj_deleteModel(m_);
    throw std::runtime_error("模型必须是 9 个 hinge 关节（nq = nv = njnt = 9）：" + model_path);
  }
  m_->opt.disableflags |= mjDSBL_CONTACT;   // 和 base.py 一样：controller 的名义模型不算接触
  d_ = mj_makeData(m_);
  site_ = mj_name2id(m_, mjOBJ_SITE, tcp_site.c_str());
  const int key = mj_name2id(m_, mjOBJ_KEY, "home");
  if (!d_ || site_ < 0 || key < 0) {
    if (d_) mj_deleteData(d_);
    mj_deleteModel(m_);
    throw std::runtime_error(site_ < 0 ? "模型里没有 site " + tcp_site : "模型里没有 keyframe 'home'");
  }
  // qvel 恒为 0 → mj_rne(flg_acc=0) 只剩重力；cvel / cdof_dot 不会被写，清零一次即可
  mju_zero(d_->qvel, m_->nv);
  mju_zero(d_->cvel, 6 * m_->nbody);
  mju_zero(d_->cdof_dot, 6 * m_->nv);

  for (int j = 0; j < NJ; ++j) {
    q_lo_[j] = m_->jnt_range[2 * j];
    q_hi_[j] = m_->jnt_range[2 * j + 1];
    vmax_[j] = JOINT_VMAX[j];
  }
  q_rest_ = Eigen::Map<const Vec9>(m_->key_qpos + key * m_->nq);
  q_ref_ = q_rest_;

  p_ = defaults;
  for (const auto& kv : params) p_[kv.first] = kv.second;
  BaseParams& p = bp_;
  p.K_pos = param("K_pos");
  p.K_ori = param("K_ori");
  p.v_max = param("v_max");
  p.w_max = param("w_max");
  p.a_max = param("a_max");
  p.alpha_max = param("alpha_max");
  p.w_pos = param("w_pos");
  p.w_ori = param("w_ori");
  p.w_wrist = param("w_wrist");
  p.lam = param("lam");
  p.k_post = param("k_post");
  p.margin = param("margin");
  // = IKController.weights()
  Wx_ << p.w_pos, p.w_pos, p.w_pos, p.w_ori, p.w_ori, p.w_ori;
  Wq_ << 1, 1, 1, 1, 1, 1, 1, p.w_wrist, p.w_wrist;
  // = base.py：IK 的 wrist joint limit 比 MJCF 窄（MJCF 保持 generic）
  const double lim[2] = {param("wrist_lim_pitch") * M_PI / 180.0, param("wrist_lim_roll") * M_PI / 180.0};
  for (int k = 0; k < 2; ++k) {
    q_lo_[7 + k] = std::min(std::max(q_lo_[7 + k], -lim[k]), lim[k]);
    q_hi_[7 + k] = std::min(std::max(q_hi_[7 + k], -lim[k]), lim[k]);
  }
  q_lo_m_ = q_lo_.array() + p.margin;
  q_hi_m_ = q_hi_.array() - p.margin;
}

IKController::~IKController() {
  if (d_) mj_deleteData(d_);
  if (m_) mj_deleteModel(m_);
}

double IKController::param(const std::string& key) const {
  const auto it = p_.find(key);
  if (it == p_.end()) throw std::runtime_error("缺少参数 " + key);
  return it->second;
}

void IKController::jacobian(const Vec9& q, Mat69& J) noexcept {
  Eigen::Map<Vec9>(d_->qpos) = q;
  mj_kinematics(m_, d_);
  mj_comPos(m_, d_);
  mj_jacSite(m_, d_, jac_rm_.data(), jac_rm_.data() + 3 * NJ, site_);
  J = jac_rm_;
}

void IKController::mass_diag(Vec9& out) noexcept {
  mj_makeM(m_, d_);                        // update() 已经做过 mj_kinematics + mj_comPos
  mj_fullM(m_, d_, Mfull_.data());
  out = Mfull_.diagonal();
}

void IKController::reset(const Vec9& q) noexcept {
  q_ref_ = q;
  dq_prev_.setZero();
  v_prev_.setZero();
  has_ref_ = true;
}

void IKController::set_q_ref(const Vec9& q) noexcept {
  if (!has_ref_) {
    reset(q);
  } else {
    q_ref_ = q;
  }
}

void IKController::fk(const Vec9& q, Vec3& pos, Mat3& rot) noexcept {
  Eigen::Map<Vec9>(d_->qpos) = q;
  mj_kinematics(m_, d_);
  pos = Eigen::Map<const Vec3>(d_->site_xpos + 3 * site_);
  rot = Eigen::Map<const RowMat3>(d_->site_xmat + 9 * site_);
}

const JointCommand& IKController::update(const Vec9& q, const Vec3& target_pos, const Mat3& target_rot,
                                         const Vec3& target_vel, const Vec3& target_omega) noexcept {
  const auto t0 = Clock::now();
  if (!has_ref_) reset(q);
  const BaseParams& p = bp_;

  // 1. 名义模型：FK + 雅可比 + 重力。mj_kinematics + mj_comPos + mj_rne(qvel=0) 和 Python 里
  //    mj_forward 之后的 qfrc_bias 逐位相同，但省掉了 mj_forward 的其余部分（质量矩阵、约束……）
  Eigen::Map<Vec9>(d_->qpos) = q_ref_;
  mj_kinematics(m_, d_);
  mj_comPos(m_, d_);
  mj_jacSite(m_, d_, jac_rm_.data(), jac_rm_.data() + 3 * NJ, site_);
  mj_rne(m_, d_, 0, tau_.data());
  J_ = jac_rm_;
  const double* xmat = d_->site_xmat + 9 * site_;
  x_ = Eigen::Map<const Vec3>(d_->site_xpos + 3 * site_);
  R_ = Eigen::Map<const RowMat3>(xmat);

  // 2. 期望 TCP 速度
  const Vec3 e_pos = target_pos - x_;
  const Vec3 e_rot = rot_error(target_rot, xmat);
  Vec3 v_lin = target_vel + feedback(e_pos, p.K_pos, p.v_max, p.a_max);
  Vec3 v_ang = target_omega + feedback(e_rot, p.K_ori, p.w_max, p.alpha_max);
  v_lin *= std::min(1.0, p.v_max / (v_lin.norm() + 1e-12));
  v_ang *= std::min(1.0, p.w_max / (v_ang.norm() + 1e-12));
  Vec3 dv_lin = v_lin - v_prev_.head<3>();
  Vec3 dv_ang = v_ang - v_prev_.tail<3>();
  dv_lin *= std::min(1.0, p.a_max * dt_ / (dv_lin.norm() + 1e-12));
  dv_ang *= std::min(1.0, p.alpha_max * dt_ / (dv_ang.norm() + 1e-12));
  v_prev_.head<3>() += dv_lin;
  v_prev_.tail<3>() += dv_ang;

  // 3. 子类：v (6) → dq (9)
  solve(J_, v_prev_, q_ref_, dq_);

  // 4. 安全网：速度等比例缩放 + 限位裁剪
  dq_ *= std::min(1.0, (vmax_.array() / (dq_.array().abs() + 1e-12)).minCoeff());
  const Vec9 q_new = (q_ref_ + dq_ * dt_).cwiseMax(q_lo_m_).cwiseMin(q_hi_m_);
  dq_ = (q_new - q_ref_) / dt_;
  q_ref_ = q_new;
  dq_prev_ = dq_;

  // 5. 命令；τ_ff = 全 9-DoF 模型的重力
  cmd_.q_des = q_new;
  cmd_.dq_des = dq_;
  cmd_.tau_ff = tau_;
  compute_us_ = std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
  return cmd_;
}

}  // namespace armctrl
