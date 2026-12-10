// = controllers/dls.py：加权阻尼最小二乘（weighted DLS）+ 自适应阻尼 + 零空间 posture / 限位排斥。闭式解，无迭代。
//
//   J# = Wq⁻¹Jᵀ (J Wq⁻¹ Jᵀ + λ² Wx⁻¹)⁻¹,   dq = J#·v + (I − J#J)·dq_0
//   dq_0 = k_post (q_rest − q) + k_lim (lo² − up²)
#pragma once

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <Eigen/LU>

#include "armctrl/ik_controller.hpp"

namespace armctrl {

class DlsController final : public IKController {
 public:
  DlsController(const std::string& model_path, const std::string& tcp_site, const ParamMap& params = {},
                double dt = CONTROL_DT);
  static ParamMap defaults();   // = dls.Controller.DEFAULTS
  const char* name() const noexcept override { return "dls"; }

  double last_sigma_min() const noexcept { return smin_; }   // J·Wq^-1/2 的最小奇异值
  double last_lambda2() const noexcept { return lam2_; }     // 实际用的 λ²

 protected:
  void solve(const Mat69& J, const Vec6& v, const Vec9& q, Vec9& dq) noexcept override;

 private:
  double lam_max_, sigma_eps_, k_lim_, lim_zone_;
  Vec9 Wq_inv_, zone_, hi_zone_, lo_zone_;
  Vec6 Wx_inv_;
  // 固定大小的分解器：放成成员，tick 里不构造
  Eigen::SelfAdjointEigenSolver<Mat6> eig_;
  Eigen::LLT<Mat6> llt_;
  Eigen::PartialPivLU<Mat6> lu_;
  double smin_ = 0.0, lam2_ = 0.0;
};

}  // namespace armctrl
