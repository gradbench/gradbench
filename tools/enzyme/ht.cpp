#include "gradbench/evals/ht.hpp"
#include "enzyme.h"
#include "gradbench/main.hpp"
#include <algorithm>

// Number of Jacobian columns computed per forward pass, using Enzyme's vector
// (batched) forward mode. The shadow of each argument holds W tangents, stored
// one after the other with a stride of the argument's size.
constexpr int W = 4;

void ht_objective_complicated(const double* const theta, const double* const us,
                              const ht::DataLightMatrix* data, double* err) {
  ht::objective(theta, us, data, err);
}

void d_ht_objective_complicated(double const* theta, double const* d_theta,
                                size_t theta_size, const double* const us,
                                const double* const d_us, size_t us_size,
                                const ht::DataLightMatrix* data, double* err,
                                double* d_err, size_t err_size) {
  __enzyme_fwddiff(ht_objective_complicated, enzyme_width, W, enzyme_dupv,
                   sizeof(double) * theta_size, theta, d_theta, enzyme_dupv,
                   sizeof(double) * us_size, us, d_us, enzyme_const, data,
                   enzyme_dupnoneedv, sizeof(double) * err_size, err, d_err);
}

void compute_ht_complicated_J(const std::vector<double>& theta,
                              const std::vector<double>& us,
                              const ht::DataLightMatrix& data,
                              std::vector<double>*       err,
                              std::vector<double>*       pJ) {
  int                 ncols = 2 + theta.size();
  int                 Jrows = err->size();
  std::vector<double> d_theta(W * theta.size());
  std::vector<double> d_err(W * err->size());
  std::vector<double> d_us(W * us.size());

#pragma omp parallel for firstprivate(d_theta, d_err, d_us)
  for (int c0 = 0; c0 < ncols; c0 += W) {
    std::fill(d_theta.begin(), d_theta.end(), 0);
    std::fill(d_us.begin(), d_us.end(), 0);
    for (int w = 0; w < W && c0 + w < ncols; w++) {
      int i = c0 + w;
      if (i >= 2) {
        d_theta[w * theta.size() + i - 2] = 1;
      } else {
        for (size_t j = 0; j < us.size(); j++) {
          d_us[w * us.size() + j] = (1 + i + j) % 2;
        }
      }
    }
    d_ht_objective_complicated(theta.data(), d_theta.data(), theta.size(),
                               us.data(), d_us.data(), us.size(), &data,
                               err->data(), d_err.data(), err->size());
    for (int w = 0; w < W && c0 + w < ncols; w++) {
      std::copy(&d_err[w * Jrows], &d_err[(w + 1) * Jrows],
                &(*pJ)[(c0 + w) * Jrows]);
    }
  }
}

void ht_objective_simple(const double* const        theta,
                         const ht::DataLightMatrix* data, double* err) {
  ht::objective(theta, data, err);
}

void d_ht_objective_simple(double const* theta, double const* d_theta,
                           size_t theta_size, const ht::DataLightMatrix* data,
                           double* err, double* d_err, size_t err_size) {
  __enzyme_fwddiff(ht_objective_simple, enzyme_width, W, enzyme_dupv,
                   sizeof(double) * theta_size, theta, d_theta, enzyme_const,
                   data, enzyme_dupnoneedv, sizeof(double) * err_size, err,
                   d_err);
}

void compute_ht_simple_J(const std::vector<double>& theta,
                         const ht::DataLightMatrix& data,
                         std::vector<double>* err, std::vector<double>* pJ) {
  int                 ncols = theta.size();
  int                 Jrows = err->size();
  std::vector<double> d_theta(W * theta.size());
  std::vector<double> d_err(W * err->size());

#pragma omp parallel for firstprivate(d_theta, d_err)
  for (int c0 = 0; c0 < ncols; c0 += W) {
    std::fill(d_theta.begin(), d_theta.end(), 0);
    for (int w = 0; w < W && c0 + w < ncols; w++) {
      d_theta[w * theta.size() + c0 + w] = 1;
    }
    d_ht_objective_simple(theta.data(), d_theta.data(), theta.size(), &data,
                          err->data(), d_err.data(), err->size());
    for (int w = 0; w < W && c0 + w < ncols; w++) {
      std::copy(&d_err[w * Jrows], &d_err[(w + 1) * Jrows],
                &(*pJ)[(c0 + w) * Jrows]);
    }
  }
}

class Jacobian : public Function<ht::Input, ht::JacOutput> {
  bool                _complicated = false;
  std::vector<double> _objective;

public:
  Jacobian(ht::Input& input)
      : Function(input), _complicated(input.us.size() != 0),
        _objective(3 * input.data.correspondences.size()) {}

  void compute(ht::JacOutput& output) {
    int err_size          = 3 * _input.data.correspondences.size();
    int ncols             = (_complicated ? 2 : 0) + _input.theta.size();
    output.jacobian_ncols = ncols;
    output.jacobian_nrows = err_size;
    output.jacobian.resize(err_size * ncols);

    if (_input.us.size() == 0) {
      compute_ht_simple_J(_input.theta, _input.data, &_objective,
                          &output.jacobian);
    } else {
      compute_ht_complicated_J(_input.theta, _input.us, _input.data,
                               &_objective, &output.jacobian);
    }
  }
};

int main(int argc, char* argv[]) {
  return generic_main(argc, argv,
                      {{"objective", function_main<ht::Objective>},
                       {"jacobian", function_main<Jacobian>}});
}
