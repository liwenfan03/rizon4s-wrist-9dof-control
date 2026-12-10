// = controllers/qp.py：两个 QP 的 differential IK，求解器 DAQP（C 库，和 pip daqp 同版本 0.12.0）。
//
//   第 1 个 QP（TCP task）：
//     min_dq  ‖J·dq − v‖²_Wx + λ²‖dq‖²_Wq + w_post‖dq − k_post(q_post − q)‖²
//     s.t.    lb ≤ dq ≤ ub   （位置刹车 ∩ 速度上限 ∩ 加速度上限；冲突时加速度让位）
//     λ 自适应：σ_min(J·W^½) < sigma_eps 时 λ² = lam² + (1 − (σ_min/sigma_eps)²)·lam_max²
//   第 2 个 QP（null-space task，严格优先级，null = 1 时才解）：
//     min_dq  ‖dq − dq_null‖²_Wn + ‖dq − dq_prev‖²_A
//     s.t.    J·dq = J·dq₁ ， lb ≤ dq ≤ ub
//             ∇ℓᵀdq ≥ min(∇ℓᵀdq₁, −man_alpha·(ℓ − ℓ_min))     （man_alpha > 0 时）
//   Wq = 基本权重 × soft velocity limit 系数；dq_null = posture + joint-limit avoidance + k_man·∇ℓ；
//   Wn = Wq × (1 + lim_weight·s²)；A = (T_smooth/dt)·M_ii/max(M_ii)；
//   ℓ = ½ log det(J W Jᵀ)，W = Wq⁻¹（静态），∇ℓ 解析。细节见 qp.py 的 docstring。
//
// 盒约束用 DAQP 的 simple bounds（ms = n）；第 2 个 QP 另加 barrier 1 行不等式（sense = 0）和 6 行等式（sense = 5），
// 顺序和 qpsolvers 传给 daqp 的一样（bounds、G、A）。
// workspace 在构造时分配一次，每个 tick 冷启动，和 Python 每次调用 daqp_quadprog 的结果一致。
#pragma once

#include <memory>

#include <Eigen/Cholesky>

#include "armctrl/ik_controller.hpp"

namespace armctrl {

class QpController final : public IKController {
 public:
  QpController(const std::string& model_path, const std::string& tcp_site, const ParamMap& params = {},
               double dt = CONTROL_DT);
  ~QpController() override;
  static ParamMap defaults();   // = qp.Controller.DEFAULTS
  const char* name() const noexcept override { return "qp"; }

  int n_fail() const noexcept { return n_fail_; }            // 第 1 个 QP 失败、用了无约束解兜底的次数
  int n_fail_null() const noexcept { return n_fail_null_; }  // 第 2 个 QP 失败（用第 1 个 QP 的结果）的次数
  int last_exitflag() const noexcept { return exitflag_; }   // 第 1 个 QP 的 DAQP exitflag（> 0 = 成功）
  int last_iterations() const noexcept { return iters_; }
  // 上一个 tick 的 σ_min、ℓ（奇异处理打开时才算，否则 NaN）和实际用的 λ²
  double last_sigma_min() const noexcept { return sigma_min_; }
  double last_manip() const noexcept { return ell_; }
  double last_lambda2() const noexcept { return lam2_; }
  double manip_min() const noexcept { return ell_min_; }
  const Vec9& q_post() const noexcept { return q_post_; }

  // ℓ = ½ log det(J W Jᵀ)、σ_min、∇ℓ（= qp.py 的 manipulability()）。不分配内存
  void manipulability(const Mat69& J, double& ell, double& sigma_min, Vec9& grad) const noexcept;

 protected:
  void solve(const Mat69& J, const Vec6& v, const Vec9& q, Vec9& dq) noexcept override;

 private:
  struct Daqp;                       // DAQP 的 C 结构体藏在 .cpp 里
  std::unique_ptr<Daqp> qp_;         // 第 1 个 QP：只有盒约束
  std::unique_ptr<Daqp> qp_null_;    // 第 2 个 QP：盒约束 + 6 行等式
  std::unique_ptr<Daqp> qp_bar_;     // 第 2 个 QP + manipulability barrier：盒约束 + 1 行不等式 + 6 行等式
  double w_post_, T_brake_;
  double vsoft_lo_, vsoft_hi_, vsoft_gain_;
  bool null_;
  double k_null_post_, k_lim_, lim_act_, lim_weight_, T_smooth_;
  double lam_max_, sigma_eps_, man_alpha_, k_man_, ell_min_;
  bool sing_;
  double sigma_min_, ell_, lam2_;
  Vec9 amax_, post_mask_, q_mid_, q_half_, q_post_, W_man_;
  Eigen::LLT<Mat9> llt_;             // 兜底用
  int n_fail_ = 0, n_fail_null_ = 0, exitflag_ = 0, iters_ = 0;
};

}  // namespace armctrl
