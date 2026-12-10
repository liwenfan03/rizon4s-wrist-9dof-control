// armctrl_cpp：把 C++ 的 DlsController / QpController 暴露给 Python。
// 薄外壳在 controllers/dls_cpp.py、controllers/qp_cpp.py（接口和 Python 版 controller 一样）。
//
// 结果属性（q_des、x、J……）是指向 C++ 内存的只读 numpy 视图，下一次 update() 会被覆盖；要保存就 .copy()。
#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "armctrl/dls_controller.hpp"
#include "armctrl/qp_controller.hpp"

namespace py = pybind11;
using namespace armctrl;

PYBIND11_MODULE(armctrl_cpp, m) {
  m.doc() = "9-DoF differential IK (DLS / QP) in C++";
  m.attr("NJ") = NJ;
  m.attr("CONTROL_DT") = CONTROL_DT;
  m.def("mujoco_version", &mujoco_version);

  constexpr auto view = py::return_value_policy::reference_internal;
  py::class_<IKController>(m, "IKController")
      .def("reset", &IKController::reset, py::arg("q"))
      .def("clear", &IKController::clear, "下一次 update 用测量值重置（= Python 里 q_ref = None）")
      .def("set_q_ref", &IKController::set_q_ref, py::arg("q"))
      .def_property_readonly("has_ref", &IKController::has_ref)
      .def(
          "update",
          [](IKController& c, const Vec9& q, const Vec3& pos, const Mat3& rot, const Vec3& vel, const Vec3& omega) {
            c.update(q, pos, rot, vel, omega);
          },
          py::arg("q"), py::arg("target_pos"), py::arg("target_rot"), py::arg("target_vel"), py::arg("target_omega"))
      .def(
          "fk",
          [](IKController& c, const Vec9& q) {
            Vec3 pos;
            Mat3 rot;
            c.fk(q, pos, rot);
            return py::make_tuple(pos, rot);
          },
          py::arg("q"))
      .def_property_readonly(
          "q_des", [](const IKController& c) -> const Vec9& { return c.command().q_des; }, view)
      .def_property_readonly(
          "dq_des", [](const IKController& c) -> const Vec9& { return c.command().dq_des; }, view)
      .def_property_readonly(
          "tau_ff", [](const IKController& c) -> const Vec9& { return c.command().tau_ff; }, view)
      .def_property_readonly("q_ref", &IKController::q_ref, view)
      .def_property_readonly("dq_prev", &IKController::dq_prev, view)
      .def_property_readonly("v_prev", &IKController::v_prev, view)
      .def_property_readonly("x", &IKController::x, view)
      .def_property_readonly("R", &IKController::R, view)
      .def_property_readonly("J", &IKController::J, view)
      .def_property_readonly("compute_us", &IKController::compute_us)
      .def_property_readonly("q_lo", &IKController::q_lo, view)
      .def_property_readonly("q_hi", &IKController::q_hi, view)
      .def_property_readonly("q_rest", &IKController::q_rest, view)
      .def_property_readonly("vmax", &IKController::vmax, view)
      .def_property_readonly("dt", &IKController::dt)
      .def_property_readonly("site_id", &IKController::site_id)
      .def_property_readonly("params", &IKController::params)
      .def_property_readonly("name", &IKController::name);

  py::class_<DlsController, IKController>(m, "DlsController")
      .def(py::init<const std::string&, const std::string&, const ParamMap&, double>(), py::arg("model_path"),
           py::arg("tcp_site"), py::arg("params") = ParamMap{}, py::arg("dt") = CONTROL_DT)
      .def_static("defaults", &DlsController::defaults)
      .def_property_readonly("last_sigma_min", &DlsController::last_sigma_min)
      .def_property_readonly("last_lambda2", &DlsController::last_lambda2);

  py::class_<QpController, IKController>(m, "QpController")
      .def(py::init<const std::string&, const std::string&, const ParamMap&, double>(), py::arg("model_path"),
           py::arg("tcp_site"), py::arg("params") = ParamMap{}, py::arg("dt") = CONTROL_DT)
      .def_static("defaults", &QpController::defaults)
      .def_property_readonly("n_fail", &QpController::n_fail)
      .def_property_readonly("n_fail_null", &QpController::n_fail_null)
      .def_property_readonly("last_exitflag", &QpController::last_exitflag)
      .def_property_readonly("last_iterations", &QpController::last_iterations)
      .def_property_readonly("last_sigma_min", &QpController::last_sigma_min)
      .def_property_readonly("last_manip", &QpController::last_manip)
      .def_property_readonly("last_lambda2", &QpController::last_lambda2)
      .def_property_readonly("manip_min", &QpController::manip_min)
      .def_property_readonly("q_post", &QpController::q_post, view)
      .def(
          "manipulability",
          [](const QpController& c, const Mat69& J) {
            double ell, smin;
            Vec9 g;
            c.manipulability(J, ell, smin, g);
            return py::make_tuple(ell, smin, g);
          },
          py::arg("J"));
}
