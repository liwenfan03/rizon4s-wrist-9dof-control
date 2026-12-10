// 纯 C++ 计时（不经过 Python）：每个 controller 连续跑 N 个 tick，统计 update() 的用时分布，
// 并检查计时循环里有没有堆分配。
//
//   ./bench_tick                                   # 默认：mount 0，200k tick，重复 3 次，用合成的圆 + 姿态摆动
//   ./bench_tick --params-dls ../../results/tuned/dls.json --params-qp ../../results/tuned/qp.json
//   ./bench_tick --replay targets.bin              # 回放录下来的目标序列（compare_with_python.py --dump-targets）
//   ./bench_tick --mount 90 --ticks 500000 --repeat 5 --rt
//
// 没有 plant：把 q_ref 当成测量值喂回去（update 只在第一个 tick 用测量值）。
#include <sched.h>
#include <sys/mman.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

#include <Eigen/Geometry>
#include <mujoco/mujoco.h>

#include "armctrl/dls_controller.hpp"
#include "armctrl/qp_controller.hpp"

extern "C" {
int armctrl_alloc_hook_install(void);
void armctrl_alloc_count_enable(int on);
long armctrl_alloc_count(void);
}

using namespace armctrl;
using Clock = std::chrono::steady_clock;

namespace {

struct Target {
  Vec3 pos, vel, omega;
  Mat3 rot;
};

// tune.py 存的 json：取第一个 "params": {...} 里的 "key": number（这些文件就是这种扁平格式）
ParamMap read_params(const std::string& path) {
  ParamMap p;
  if (path.empty()) return p;
  std::ifstream f(path);
  if (!f) {
    std::fprintf(stderr, "打不开 %s\n", path.c_str());
    std::exit(1);
  }
  std::stringstream ss;
  ss << f.rdbuf();
  const std::string s = ss.str();
  size_t a = s.find("\"params\"");
  a = a == std::string::npos ? s.find('{') : s.find('{', a);
  const size_t b = s.find('}', a);
  if (a == std::string::npos || b == std::string::npos) return p;
  const std::string body = s.substr(a + 1, b - a - 1);
  size_t i = 0;
  while ((i = body.find('"', i)) != std::string::npos) {
    const size_t j = body.find('"', i + 1);
    const size_t c = body.find(':', j);
    if (j == std::string::npos || c == std::string::npos) break;
    p[body.substr(i + 1, j - i - 1)] = std::strtod(body.c_str() + c + 1, nullptr);
    i = body.find(',', c);
    if (i == std::string::npos) break;
  }
  return p;
}

Mat3 rot_axis(int axis, double ang) {
  return Eigen::AngleAxisd(ang, Vec3::Unit(axis)).toRotationMatrix();
}

// world 系角速度 ≈ log(R₊ R₋ᵀ) / (2dt)（和 scenarios.py 一样的中心差分）
Vec3 omega_fd(const Mat3& Rp, const Mat3& Rm, double dt) {
  const Eigen::Matrix<double, 3, 3, Eigen::RowMajor> dR = Rp * Rm.transpose();
  double q[4], w[3];
  mju_mat2Quat(q, dR.data());
  mju_quat2Vel(w, q, 2 * dt);
  return Vec3(w[0], w[1], w[2]);
}

// 合成目标：水平圆 r = 8 cm、0.15 m/s，同时绕 x / y 摆 ±15°（类似 S3_fig8 的姿态）
std::vector<Target> make_circle(const Vec3& p0, const Mat3& R0, int n, double dt) {
  const double r = 0.08, speed = 0.15, w = speed / r, ang = 15.0 * M_PI / 180.0;
  auto pose = [&](double t, Vec3& p, Mat3& R) {
    p = p0 + r * Vec3(std::sin(w * t), std::cos(w * t) - 1, 0);
    R = rot_axis(0, ang * std::sin(w * t)) * rot_axis(1, ang * std::sin(2 * w * t)) * R0;
  };
  std::vector<Target> T(n);
  for (int k = 0; k < n; ++k) {
    const double t = k * dt;
    Vec3 pm, pp;
    Mat3 Rm, Rp;
    pose(t, T[k].pos, T[k].rot);
    pose(t - dt, pm, Rm);
    pose(t + dt, pp, Rp);
    T[k].vel = (pp - pm) / (2 * dt);
    T[k].omega = omega_fd(Rp, Rm, dt);
  }
  return T;
}

// 二进制：int64 N，然后 N × 18 个 double（pos 3, rot 9 行优先, vel 3, omega 3）
std::vector<Target> read_replay(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  int64_t n = 0;
  if (!f || !f.read(reinterpret_cast<char*>(&n), sizeof(n)) || n <= 0) {
    std::fprintf(stderr, "读不了回放文件 %s\n", path.c_str());
    std::exit(1);
  }
  std::vector<double> buf(static_cast<size_t>(n) * 18);
  f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size() * sizeof(double)));
  std::vector<Target> T(n);
  for (int64_t k = 0; k < n; ++k) {
    const double* b = buf.data() + 18 * k;
    T[k].pos = Eigen::Map<const Vec3>(b);
    T[k].rot = Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(b + 3);
    T[k].vel = Eigen::Map<const Vec3>(b + 12);
    T[k].omega = Eigen::Map<const Vec3>(b + 15);
  }
  return T;
}

struct Stats {
  double median, p99, p999, max, mean;
};

Stats stats(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  auto pct = [&](double q) { return v[std::min(v.size() - 1, static_cast<size_t>(q * (v.size() - 1) + 0.5))]; };
  double s = 0;
  for (double x : v) s += x;
  return {pct(0.5), pct(0.99), pct(0.999), v.back(), s / v.size()};
}

struct Run {
  Stats internal, external;
  long allocs;
  double extra;   // QP: 平均 DAQP 迭代次数 / DLS: 加了自适应阻尼的 tick 比例
  int extra_max;  // QP: 最多迭代次数
};

template <class C>
Run run_once(C& ctrl, const std::vector<Target>& T, int ticks, int warmup) {
  std::vector<double> t_int(ticks), t_ext(ticks);
  ctrl.clear();
  Vec9 q = ctrl.q_rest();
  double extra = 0, lam2_0 = 0;
  int extra_max = 0;
  if constexpr (std::is_same_v<C, DlsController>) lam2_0 = ctrl.params().at("lam") * ctrl.params().at("lam");
  const int n = static_cast<int>(T.size());
  for (int k = -warmup; k < ticks; ++k) {
    const Target& tg = T[static_cast<size_t>((k + warmup) % n)];
    if (k == 0) armctrl_alloc_count_enable(1);
    const auto t0 = Clock::now();
    const JointCommand& cmd = ctrl.update(q, tg.pos, tg.rot, tg.vel, tg.omega);
    const auto t1 = Clock::now();
    q = cmd.q_des;   // 理想跟踪
    if (k >= 0) {
      t_int[k] = ctrl.compute_us();
      t_ext[k] = std::chrono::duration<double, std::micro>(t1 - t0).count();
      if constexpr (std::is_same_v<C, QpController>) {
        extra += ctrl.last_iterations();
        extra_max = std::max(extra_max, ctrl.last_iterations());
      } else {
        extra += ctrl.last_lambda2() > lam2_0 ? 1 : 0;
      }
    }
  }
  armctrl_alloc_count_enable(0);
  const long allocs = armctrl_alloc_count();
  return {stats(t_int), stats(t_ext), allocs, extra / ticks, extra_max};
}

void print_stats(const char* label, const Stats& s) {
  std::printf("    %-9s median %6.2f  p99 %6.2f  p99.9 %6.2f  max %7.2f  mean %6.2f µs\n", label, s.median, s.p99,
              s.p999, s.max, s.mean);
}

template <class C>
void bench(const char* name, C& ctrl, const std::vector<Target>& T, int ticks, int repeat) {
  std::printf("\n== %s：%d tick × %d 次\n", name, ticks, repeat);
  int best = 0;
  std::vector<Run> runs;
  for (int r = 0; r < repeat; ++r) {
    const long a0 = armctrl_alloc_count();
    Run run = run_once(ctrl, T, ticks, 2000);
    run.allocs -= a0;
    runs.push_back(run);
    if constexpr (std::is_same_v<C, QpController>) {
      std::printf("  run %d  (堆分配 %ld 次, DAQP 迭代 平均 %.3f / 最多 %d)\n", r + 1, run.allocs, run.extra, run.extra_max);
    } else {
      std::printf("  run %d  (堆分配 %ld 次, 自适应阻尼生效的 tick 比例 %.3f)\n", r + 1, run.allocs, run.extra);
    }
    print_stats("internal", run.internal);
    print_stats("external", run.external);
    if (run.internal.p99 < runs[best].internal.p99) best = r;
  }
  const Run& b = runs[best];
  std::printf("  best (run %d, 按 internal p99)：\n", best + 1);
  print_stats("internal", b.internal);
  print_stats("external", b.external);
}

void try_realtime() {
#if defined(__linux__)
  if (mlockall(MCL_CURRENT | MCL_FUTURE) != 0) std::perror("mlockall");
  sched_param sp{};
  sp.sched_priority = 80;
  if (sched_setscheduler(0, SCHED_FIFO, &sp) != 0) std::perror("sched_setscheduler(SCHED_FIFO)（需要 root 或 rtprio）");
#else
  std::printf("--rt 只在 Linux 上生效（SCHED_FIFO + mlockall）\n");
#endif
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_dir = ARMCTRL_MODEL_DIR, mount = "0", site = "tool_flange", replay, pdls, pqp;
  int ticks = 200000, repeat = 3;
  bool rt = false;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "%s 缺少参数\n", a.c_str());
        std::exit(1);
      }
      return argv[++i];
    };
    if (a == "--ticks") ticks = std::stoi(next());
    else if (a == "--repeat") repeat = std::stoi(next());
    else if (a == "--mount") mount = next();
    else if (a == "--model-dir") model_dir = next();
    else if (a == "--site") site = next();
    else if (a == "--replay") replay = next();
    else if (a == "--params-dls") pdls = next();
    else if (a == "--params-qp") pqp = next();
    else if (a == "--rt") rt = true;
    else {
      std::fprintf(stderr, "用法: %s [--ticks N] [--repeat R] [--mount 0|90] [--replay file] "
                           "[--params-dls f.json] [--params-qp f.json] [--rt]\n", argv[0]);
      return 1;
    }
  }
  const std::string xml = model_dir + "/scene_mount" + mount + ".xml";
  const int hook = armctrl_alloc_hook_install();
  if (rt) try_realtime();

  try {
    DlsController dls(xml, site, read_params(pdls));
    QpController qp(xml, site, read_params(pqp));
    Vec3 p0;
    Mat3 R0;
    dls.fk(dls.q_rest(), p0, R0);
    const std::vector<Target> T =
        replay.empty() ? make_circle(p0, R0, static_cast<int>(2 * M_PI * 0.08 / 0.15 / CONTROL_DT), CONTROL_DT)
                       : read_replay(replay);
    std::printf("MuJoCo %s，模型 %s，目标 %s（%zu 个点，循环使用）\n", mj_versionString(), xml.c_str(),
                replay.empty() ? "合成圆 + 姿态摆动" : replay.c_str(), T.size());
    // 自检：故意分配一次，确认计数器真的能抓到
    bool hook_ok = false;
    if (hook) {
      const long a0 = armctrl_alloc_count();
      armctrl_alloc_count_enable(1);
      void* volatile probe = std::malloc(64);
      armctrl_alloc_count_enable(0);
      std::free(probe);
      hook_ok = armctrl_alloc_count() > a0;
    }
    std::printf("堆分配检测：%s\n", !hook ? "不支持（只在 macOS / glibc 上）" : hook_ok ? "开（自检通过）" : "自检失败，计数不可信");
    bench("DLS", dls, T, ticks, repeat);
    bench("QP (DAQP)", qp, T, ticks, repeat);
    std::printf("\nQP 失败兜底次数：%d\n", qp.n_fail());
  } catch (const std::exception& e) {
    std::fprintf(stderr, "错误：%s\n", e.what());
    return 1;
  }
  return 0;
}
