#define EIGEN_NO_DEBUG
#include <Eigen/Dense>
#include <iomanip>
#include <iostream>
#include <limits>
#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

using std::vector;
namespace E = Eigen;

struct SNNConfig {
  E::VectorXd i0;
  E::VectorXd u0;
  E::MatrixXd V;
  E::VectorXd b;
  double theta;
  double alpha;
  double beta;
  size_t T;
  size_t neurons_n;
};

const double pos_inf = std::numeric_limits<double>::infinity();
const double neg_inf = -std::numeric_limits<double>::infinity();

double geometric_series(double r, size_t n) {
  if (r == 1) {
    return n + 1;
  } else {
    return (1 - pow(r, n + 1)) / (1 - r);
  }
}

template <typename Derived> std::vector<int> where(const Eigen::ArrayBase<Derived> &mask) {
  static_assert(std::is_same<typename Derived::Scalar, bool>::value,
                "where() requires a boolean Array");

  std::vector<int> indices;
  indices.reserve(mask.size());

  for (int i = 0; i < mask.size(); ++i) {
    if (mask(i)) {
      indices.push_back(i);
    }
  }
  return indices;
}

size_t __compute_regions(const SNNConfig &conf) {
  const vector<double> gDiv = ([&] {
    vector<double> gDiv;
    gDiv.push_back(-1);
    for (size_t t = 1; t <= conf.T; ++t) {
      double sum = 0;
      for (size_t k = 1; k <= t; ++k) {
        double innerSum = 0;
        for (size_t l = 1; l <= k; ++l) {
          innerSum += pow(conf.alpha, k - l);
        }
        sum += pow(conf.beta, t - k) * innerSum;
      }
      gDiv.push_back(-1 / sum);
    }
    return gDiv;
  })();
  const vector<E::VectorXd> tDep = ([&] {
    vector<E::VectorXd> tDep;
    for (size_t t = 0; t <= conf.T; ++t) {
      tDep.push_back(pow(conf.beta, t) * conf.u0 - conf.theta * E::VectorXd::Ones(conf.neurons_n));
    }
    return tDep;
  })();

  auto run = [&](this auto self, const SNNConfig &conf, vector<E::VectorXd> &st,
                 const E::VectorXd &inputOffset, const E::VectorXd &inputVOffset,
                 const E::VectorXd &spikeSum, const E::VectorXd &lowerBound,
                 const E::VectorXd &upperBound) -> size_t {
    const auto t = st.size();
    if (t == 0) {
      throw std::invalid_argument("Spike time vector is empty.");
    }

    if (t > conf.T) {
      return 1;
    }

    const auto x = (inputOffset + tDep[t] - (conf.theta * conf.beta) * spikeSum) * gDiv[t];

    const auto swappingNeurons =
        (lowerBound.array() < x.array()) && (x.array() < upperBound.array());
    const auto swappingNeuronsIndices = where(swappingNeurons);
    const E::ArrayXd alwaysActiveNeurons = (x.array() <= lowerBound.array()).cast<double>();

    auto regions_n = 0;

    if (swappingNeuronsIndices.size() >= sizeof(unsigned long long) * 8) {
      throw std::runtime_error("Too many swapping neurons, cannot compute regions.");
    }
    for (unsigned long long i = 0; i < (1ull << swappingNeuronsIndices.size()); ++i) {
      E::VectorXd newLowerBound = lowerBound;
      E::VectorXd newUpperBound = upperBound;
      E::VectorXd newSpike = alwaysActiveNeurons.matrix();

      for (size_t j = 0; j < swappingNeuronsIndices.size(); ++j) {
        auto sjI = swappingNeuronsIndices[j];
        if ((i >> j) & 1) {
          newLowerBound(sjI) = x(sjI);
          newSpike(sjI) = 1;
        } else {
          newUpperBound(sjI) = x(sjI);
        }
      }

      // TODO: compute after branch instead
      const E::VectorXd newSpikeSum = conf.beta * spikeSum + newSpike;
      const E::VectorXd newInputVOffset = conf.alpha * inputVOffset + conf.V * newSpike;
      const E::VectorXd newInputOffset =
          conf.beta * inputOffset + pow(conf.alpha, t + 1) * conf.i0 + conf.b + newInputVOffset;
      st.push_back(std::move(newSpike));
      regions_n += self(conf, st, newInputOffset, newInputVOffset, newSpikeSum, newLowerBound,
                        newUpperBound);
      st.pop_back();
    }

    return regions_n;
  };

  const E::VectorXd initSpikeSum = E::VectorXd::Zero(conf.neurons_n);
  const E::VectorXd initInputOffset = conf.alpha * conf.i0 + conf.b;
  const E::VectorXd initInputVOffset = E::VectorXd::Zero(conf.neurons_n);
  vector<E::VectorXd> initSt = {E::VectorXd::Zero(conf.neurons_n)};
  return run(conf, initSt, initInputOffset, initInputVOffset, initSpikeSum,
             E::VectorXd::Constant(conf.neurons_n, neg_inf),
             E::VectorXd::Constant(conf.neurons_n, pos_inf));
}

size_t compute_regions(const SNNConfig &conf) {
  if (conf.V.rows() != conf.neurons_n || conf.V.rows() != conf.V.cols()) {
    throw std::invalid_argument("Malformed matrix V");
  }

  if (conf.u0.size() != conf.neurons_n) {
    throw std::invalid_argument("Malformed vector u0");
  }

  vector<E::VectorXd> initSt = {E::VectorXd::Zero(conf.neurons_n)};
  return __compute_regions(conf);
}

PYBIND11_MODULE(compute_regions_cpp, m) {
  m.doc() = "Module for computing regions of dt lif snns ";
  m.def("compute_regions", &compute_regions, py::arg("conf"),
        "Compute number of regions of r dt lif snns.");
  py::class_<SNNConfig>(m, "SNNConfig")
      .def(py::init<E::VectorXd, E::VectorXd, E::MatrixXd, E::VectorXd, double, double, double,
                    size_t, size_t>())
      .def_readwrite("i0", &SNNConfig::i0)
      .def_readwrite("u0", &SNNConfig::u0)
      .def_readwrite("V", &SNNConfig::V)
      .def_readwrite("b", &SNNConfig::b)
      .def_readwrite("theta", &SNNConfig::theta)
      .def_readwrite("alpha", &SNNConfig::alpha)
      .def_readwrite("beta", &SNNConfig::beta)
      .def_readwrite("T", &SNNConfig::T)
      .def_readwrite("neurons_n", &SNNConfig::neurons_n);
}
