#define EIGEN_NO_DEBUG
#include <Eigen/Dense>
#include <algorithm>
#include <iostream>
#include <limits>
#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

using std::vector;
namespace E = Eigen;

struct SNNConfig {
  E::VectorXd u0;
  E::MatrixXd V;
  double theta;
  double beta;
  size_t iterations;
  size_t neurons_n;
};

template <typename T> bool all_rows_size_n(const vector<vector<T>> &mat, size_t n) {
  return std::all_of(mat.begin(), mat.end(), [n](const auto &row) { return row.size() == n; });
}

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

size_t __compute_regions_simple(const SNNConfig &conf, const bool removeFlatRegions,
                                vector<E::VectorXd> &st, const E::VectorXd &lowerBound,
                                const E::VectorXd &upperBound) {
  static const auto OneV = E::VectorXd::Ones(conf.neurons_n);
  static const auto IdentityM = E::MatrixXd::Identity(conf.neurons_n, conf.neurons_n);
  const auto t = st.size();

  if (removeFlatRegions && (lowerBound.array() == upperBound.array()).any()) {
    return 0;
  }
  if (t > conf.iterations) {
    return 1;
  }
  E::VectorXd spikeSum = E::VectorXd::Zero(conf.neurons_n);
  for (size_t i = 0; i < st.size(); ++i) {
    spikeSum = spikeSum + pow(conf.beta, t - 1 - i) * st[i];
  }

  const auto x = (conf.theta * OneV - pow(conf.beta, t) * conf.u0 -
                  (conf.V - conf.beta * conf.theta * IdentityM) * spikeSum) /
                 geometric_series(conf.beta, t - 1);
  const auto swappingNeurons = (lowerBound.array() < x.array()) && (x.array() < upperBound.array());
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
      if ((i >> j) & 1) {
        newLowerBound(swappingNeuronsIndices[j]) = x(swappingNeuronsIndices[j]);
        newSpike(swappingNeuronsIndices[j]) = 1;
      } else {
        newUpperBound(swappingNeuronsIndices[j]) = x(swappingNeuronsIndices[j]);
      }
    }

    st.push_back(std::move(newSpike));
    regions_n +=
        __compute_regions_simple(conf, removeFlatRegions, st, newLowerBound, newUpperBound);
    st.pop_back();
  }

  return regions_n;
}

size_t __compute_regions_opt(const SNNConfig &conf, const bool removeFlatRegions) {
  const vector<double> geom_series = ([&] {
    std::vector<double> geom_series;
    for (size_t t = 0; t <= conf.iterations; ++t) {
      geom_series.push_back(t == 0 ? 0 : 1 / geometric_series(conf.beta, t - 1));
    }
    return geom_series;
  })();
  const vector<E::MatrixXd> spikeMt = ([&] {
    vector<E::MatrixXd> spikeMt;
    for (size_t t = 0; t <= conf.iterations; ++t) {
      const auto spikeM =
          geom_series[t] *
          (conf.V - conf.beta * conf.theta * E::MatrixXd::Identity(conf.neurons_n, conf.neurons_n));
      spikeMt.push_back(spikeM);
    }
    return spikeMt;
  })();
  const vector<E::VectorXd> tDep = ([&] {
    vector<E::VectorXd> tDep;
    for (size_t t = 0; t <= conf.iterations; ++t) {
      tDep.push_back(geom_series[t] * (conf.theta * E::VectorXd::Ones(conf.neurons_n) -
                                       pow(conf.beta, t) * conf.u0));
    }
    return tDep;
  })();

  auto run = [&](this auto self, const SNNConfig &conf, const bool removeFlatRegions,
                 vector<E::VectorXd> &st, const E::VectorXd &spikeSum,
                 const E::VectorXd &lowerBound, const E::VectorXd &upperBound) -> size_t {
    const auto t = st.size();
    if (t == 0) {
      throw std::invalid_argument("Spike time vector is empty.");
    }

    if (removeFlatRegions && (lowerBound.array() == upperBound.array()).any()) {
      return 0;
    }
    if (t > conf.iterations) {
      return 1;
    }
    const auto x = tDep[t] - spikeMt[t] * spikeSum;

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
        if ((i >> j) & 1) {
          newLowerBound(swappingNeuronsIndices[j]) = x(swappingNeuronsIndices[j]);
          newSpike(swappingNeuronsIndices[j]) = 1;
        } else {
          newUpperBound(swappingNeuronsIndices[j]) = x(swappingNeuronsIndices[j]);
        }
      }

      const E::VectorXd newSpikeSum = conf.beta * spikeSum + newSpike;
      st.push_back(std::move(newSpike));
      regions_n += self(conf, removeFlatRegions, st, newSpikeSum, newLowerBound, newUpperBound);
      st.pop_back();
    }

    return regions_n;
  };

  vector<E::VectorXd> initSt = {E::VectorXd::Zero(conf.neurons_n)};
  return run(conf, removeFlatRegions, initSt, E::VectorXd::Zero(conf.neurons_n),
             E::VectorXd::Constant(conf.neurons_n, neg_inf),
             E::VectorXd::Constant(conf.neurons_n, pos_inf));
}

size_t compute_regions(const SNNConfig &conf, bool quickp, bool removeFlatRegions) {
  if (conf.V.rows() != conf.neurons_n || conf.V.rows() != conf.V.cols()) {
    throw std::invalid_argument("Malformed matrix V");
  }

  if (conf.u0.size() != conf.neurons_n) {
    throw std::invalid_argument("Malformed vector u0");
  }

  vector<E::VectorXd> initSt = {E::VectorXd::Zero(conf.neurons_n)};
  if (quickp) {
    return __compute_regions_opt(conf, removeFlatRegions);
  } else {
    return __compute_regions_simple(conf, removeFlatRegions, initSt,
                                    E::VectorXd::Constant(conf.neurons_n, neg_inf),
                                    E::VectorXd::Constant(conf.neurons_n, pos_inf));
  }
}

PYBIND11_MODULE(compute_regions, m) {
  m.doc() = "Module for computing regions of dt lif snns ";
  m.def("compute_regions", &compute_regions, py::arg("conf"), py::arg("quick"),
        py::arg("removeFlatRegions"), "Compute number of regions of dt lif snns.");
  py::class_<SNNConfig>(m, "SNNConfig")
      .def(py::init<E::VectorXd, E::MatrixXd, double, double, size_t, size_t>())
      .def_readwrite("u0", &SNNConfig::u0)
      .def_readwrite("V", &SNNConfig::V)
      .def_readwrite("theta", &SNNConfig::theta)
      .def_readwrite("beta", &SNNConfig::beta)
      .def_readwrite("iterations", &SNNConfig::iterations)
      .def_readwrite("neurons_n", &SNNConfig::neurons_n);
}
