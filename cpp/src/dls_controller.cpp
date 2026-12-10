#include "armctrl/dls_controller.hpp"

#include <algorithm>
#include <cmath>

namespace armctrl {

ParamMap DlsController::defaults() {
  ParamMap p = base_defaults();
  p["lam_max"] = 0.1;     // 自适应阻尼上限
  p["sigma_eps"] = 0.05;  // σ_min 低于它开始加阻尼
  p["k_lim"] = 2.0;       // 限位排斥 rad/s
  p["lim_zone"] = 0.15;   // 行程两端 15% 开始推
  return p;
}

DlsController::DlsController(const std::string& model_path, const std::string& tcp_site, const ParamMap& params,
                             double dt)
    : IKController(model_path, tcp_site, params, defaults(), dt) {
  lam_max_ = param("lam_max");
  sigma_eps_ = param("sigma_eps");
  k_lim_ = param("k_lim");
  lim_zone_ = param("lim_zone");
  Wq_inv_ = Wq_.cwiseInverse();
  Wx_inv_ = Wx_.cwiseInverse();
  zone_ = lim_zone_ * (q_hi_ - q_lo_);
  hi_zone_ = q_hi_ - zone_;
  lo_zone_ = q_lo_ + zone_;
}

void DlsController::solve(const Mat69& J, const Vec6& v, const Vec9& q, Vec9& dq) noexcept {
  const BaseParams& p = bp_;
  const Mat69 JWi = J * Wq_inv_.asDiagonal();          // J·Wq⁻¹（按列缩放）
  const Mat6 JWJ = JWi * J.transpose();                // = (J Wq^-1/2)(J Wq^-1/2)ᵀ

  // 自适应阻尼：σ_min(J·Wq^-1/2)² = JWJ 的最小特征值（Python 用 SVD，数学上相同）
  eig_.compute(JWJ, Eigen::EigenvaluesOnly);
  smin_ = std::sqrt(std::max(0.0, eig_.eigenvalues()(0)));
  double lam2 = p.lam * p.lam;
  if (smin_ < sigma_eps_) {
    const double r = smin_ / sigma_eps_;
    lam2 += (1 - r * r) * (lam_max_ * lam_max_);
  }
  lam2_ = lam2;

  Mat6 A = JWJ;
  A.diagonal() += lam2 * Wx_inv_;
  // J# = Wq⁻¹Jᵀ A⁻¹ = (A⁻¹·JWi)ᵀ；A 对称正定 → Cholesky，失败了退回 LU
  Mat69 X;
  llt_.compute(A);
  if (llt_.info() == Eigen::Success) {
    X = llt_.solve(JWi);
  } else {
    lu_.compute(A);
    X = lu_.solve(JWi);
  }
  const Mat96 J_pinv = X.transpose();
  const Vec9 dq_task = J_pinv * v;

  // 零空间：posture + 限位排斥
  const Vec9 up = ((q - hi_zone_).array() / zone_.array()).cwiseMax(0.0).matrix();
  const Vec9 lo = ((lo_zone_ - q).array() / zone_.array()).cwiseMax(0.0).matrix();
  const Vec9 dq0 = p.k_post * (q_rest_ - q) + k_lim_ * (lo.array().square() - up.array().square()).matrix();
  const Mat9 N = Mat9::Identity() - J_pinv * J;
  dq = dq_task + N * dq0;
}

}  // namespace armctrl
