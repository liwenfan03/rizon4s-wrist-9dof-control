// 所有 IK controller 的公共部分 = controllers/base.py 的 IKController.update()，逐行对应。
//
// 每个 1 kHz tick：
//   1. 在 q_ref 上用名义模型算 FK、雅可比 J (6×9)、重力 g（qvel = 0 时的 qfrc_bias）
//   2. 期望 TCP 速度 v = v_ff + K·e（|v| 限幅 + 加速度限幅）
//   3. dq = solve(J, v, q_ref)                ← 子类（DLS / QP）只实现这一步
//   4. 关节速度等比例缩放 → q_ref += dq·dt → 限位裁剪
//   5. 输出 (q_des, dq_des, tau_ff)
//
// 实时规则：update() 不分配堆内存、不抛异常、不做 I/O。构造函数可以抛 std::runtime_error。
#pragma once

#include <array>
#include <map>
#include <string>

#include <Eigen/Core>

struct mjModel_;
struct mjData_;

namespace armctrl {

constexpr int NJ = 9;               // J1–J7 = Rizon 4s，J8 = wrist pitch，J9 = wrist roll
constexpr double CONTROL_DT = 0.001;

using Vec3 = Eigen::Matrix<double, 3, 1>;
using Vec6 = Eigen::Matrix<double, 6, 1>;
using Vec9 = Eigen::Matrix<double, NJ, 1>;
using Mat3 = Eigen::Matrix<double, 3, 3>;
using Mat6 = Eigen::Matrix<double, 6, 6>;
using Mat9 = Eigen::Matrix<double, NJ, NJ>;
using Mat69 = Eigen::Matrix<double, 6, NJ>;
using Mat96 = Eigen::Matrix<double, NJ, 6>;
using ParamMap = std::map<std::string, double>;

// 关节速度上限 rad/s（= base.py 的 JOINT_VMAX，估计值）
constexpr std::array<double, NJ> JOINT_VMAX = {2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 6.0, 6.0};

struct JointCommand {
  Vec9 q_des = Vec9::Zero();    // rad
  Vec9 dq_des = Vec9::Zero();   // rad/s，速度前馈
  Vec9 tau_ff = Vec9::Zero();   // N·m，9-DoF 名义模型的重力 g(q_ref)
};

const char* mujoco_version();

class IKController {
 public:
  virtual ~IKController();
  IKController(const IKController&) = delete;
  IKController& operator=(const IKController&) = delete;

  static ParamMap base_defaults();   // = IKController.DEFAULTS

  void reset(const Vec9& q) noexcept;           // q_ref = q，dq_prev = v_prev = 0
  void clear() noexcept { has_ref_ = false; }   // = Python 里 q_ref = None：下一次 update 用测量值重置
  void set_q_ref(const Vec9& q) noexcept;       // = Python 里直接给 q_ref 赋值
  bool has_ref() const noexcept { return has_ref_; }

  // 主循环每个 tick 调一次。target_rot 是 world 系旋转矩阵，target_omega 是 world 系角速度。
  const JointCommand& update(const Vec9& q, const Vec3& target_pos, const Mat3& target_rot,
                             const Vec3& target_vel, const Vec3& target_omega) noexcept;

  // 名义模型上的 TCP 位姿（不改 q_ref）
  void fk(const Vec9& q, Vec3& pos, Mat3& rot) noexcept;

  // ---- 上一次 update() 的结果
  const JointCommand& command() const noexcept { return cmd_; }
  const Vec9& q_ref() const noexcept { return q_ref_; }
  const Vec9& dq_prev() const noexcept { return dq_prev_; }
  const Vec6& v_prev() const noexcept { return v_prev_; }
  const Vec3& x() const noexcept { return x_; }       // FK(q_ref)，在积分之前（和 base.py 一样）
  const Mat3& R() const noexcept { return R_; }
  const Mat69& J() const noexcept { return J_; }
  double compute_us() const noexcept { return compute_us_; }   // update() 内部用时（steady_clock）

  // ---- 模型 / 参数
  const Vec9& q_lo() const noexcept { return q_lo_; }
  const Vec9& q_hi() const noexcept { return q_hi_; }
  const Vec9& q_rest() const noexcept { return q_rest_; }   // key "home"
  const Vec9& vmax() const noexcept { return vmax_; }
  double dt() const noexcept { return dt_; }
  int site_id() const noexcept { return site_; }
  const ParamMap& params() const noexcept { return p_; }    // DEFAULTS 合并用户参数之后
  const mjModel_* model() const noexcept { return m_; }
  virtual const char* name() const noexcept = 0;

 protected:
  // model_path: MJCF（.xml）或 MJB（.mjb）。params 里没有的键用 defaults
  IKController(const std::string& model_path, const std::string& tcp_site, const ParamMap& params,
               const ParamMap& defaults, double dt);

  // 子类：v (6) → dq (9)。不许分配内存。
  virtual void solve(const Mat69& J, const Vec6& v, const Vec9& q, Vec9& dq) noexcept = 0;

  double param(const std::string& key) const;   // 构造时用；缺了就抛

  // 名义模型在 q 上的 TCP 雅可比（6×9，jacp 3 行 + jacr 3 行）。构造时用（会覆盖内部的 mjData，不要在 update 里调）
  void jacobian(const Vec9& q, Mat69& J) noexcept;

  // 名义模型在 q_ref 上的质量矩阵对角元 M_ii（含转子惯量）。update() 里 solve() 之前已经算好 FK，
  // 这里再补 mj_makeM → mj_fullM（= Python 的 mj_forward 之后 mj_fullM）。不分配内存。
  void mass_diag(Vec9& out) noexcept;

  struct BaseParams {
    double K_pos, K_ori, v_max, w_max, a_max, alpha_max, w_pos, w_ori, w_wrist, lam, k_post, margin;
  };
  BaseParams bp_{};
  Vec6 Wx_;          // 任务权重 [w_pos×3, w_ori×3]
  Vec9 Wq_;          // 关节代价 [1×7, w_wrist×2]
  Vec9 q_lo_m_, q_hi_m_;   // 限位 ± margin

  Vec9 q_lo_, q_hi_, q_rest_, vmax_;
  double dt_;

 private:
  mjModel_* m_ = nullptr;
  mjData_* d_ = nullptr;
  int site_ = -1;
  ParamMap p_;

  bool has_ref_ = false;
  Vec9 q_ref_ = Vec9::Zero(), dq_prev_ = Vec9::Zero(), dq_ = Vec9::Zero(), tau_ = Vec9::Zero();
  Vec6 v_prev_ = Vec6::Zero();
  Vec3 x_ = Vec3::Zero();
  Mat3 R_ = Mat3::Identity();
  Mat69 J_ = Mat69::Zero();
  Eigen::Matrix<double, 6, NJ, Eigen::RowMajor> jac_rm_;   // mj_jacSite 的输出（行优先：jacp 3 行 + jacr 3 行）
  Eigen::Matrix<double, NJ, NJ, Eigen::RowMajor> Mfull_;   // mass_diag() 用的稠密质量矩阵
  JointCommand cmd_;
  double compute_us_ = 0.0;
};

}  // namespace armctrl
