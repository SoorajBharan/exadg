/*  ______________________________________________________________________
 *
 *  ExaDG - High-Order Discontinuous Galerkin for the Exa-Scale
 *
 *  Copyright (C) 2021 by the ExaDG authors
 *
 *  This program is free software: you can redistribute it and/or modify
 *  it under the terms of the GNU General Public License as published by
 *  the Free Software Foundation, either version 3 of the License, or
 *  (at your option) any later version.
 *
 *  This program is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *  GNU General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public License
 *  along with this program.  If not, see <https://www.gnu.org/licenses/>.
 *  ______________________________________________________________________
 */

#ifndef INCLUDE_CONVECTION_DIFFUSION_TIME_INT_BDF_H_
#define INCLUDE_CONVECTION_DIFFUSION_TIME_INT_BDF_H_

// deal.II
#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/lac/la_parallel_block_vector.h>

// ExaDG
#include <exadg/time_integration/lambda_functions_ale.h>
#include <exadg/time_integration/time_int_bdf_base.h>

namespace ExaDG
{
namespace ConvDiff
{
class Parameters;

template<int dim, typename Number>
class Operator;

template<typename Number>
class PostProcessorInterface;
} // namespace ConvDiff


namespace ConvDiff
{
template<int dim, typename Number>
class TimeIntBDF : public TimeIntBDFBase
{
public:
  using VectorType = dealii::LinearAlgebra::distributed::Vector<Number>;
  using BlockVectorType = dealii::LinearAlgebra::distributed::BlockVector<Number>;

  TimeIntBDF(std::shared_ptr<Operator<dim, Number>>          operator_in,
             std::shared_ptr<HelpersALE<dim, Number> const>  helpers_ale_in,
             std::shared_ptr<PostProcessorInterface<Number>> postprocessor_in,
             Parameters const &                              param_in,
             MPI_Comm const &                                mpi_comm_in,
             bool const                                      is_test_in);

  void
  set_velocities_and_times(std::vector<VectorType const *> const & velocities_in,
                           std::vector<double> const &             times_in);

  void
  extrapolate_solution(BlockVectorType & vector);

  BlockVectorType const &
  get_solution_np() const;

  void
  ale_update();

  virtual void
  print_iterations() const;

  void
  prepare_coarsening_and_refinement() final;

  void
  interpolate_after_coarsening_and_refinement() final;

  void
  initialize_vec_convective_term(VectorType const & velocity_0);

private:
  void
  allocate_vectors() final;

  std::shared_ptr<std::vector<VectorType *>>
  get_vectors();

  void
  initialize_current_solution() final;

  void
  initialize_former_multistep_dof_vectors() final;

  void
  initialize_vec_convective_term();

  void
  initialize_vec_source_term();

  double
  calculate_time_step_size() final;

  double
  recalculate_time_step_size() const final;

  void
  prepare_vectors_for_next_timestep() final;

  void
  do_timestep_solve() override;

  void
  setup_derived() final;

protected:
  /*
   * Parts of do_timestep_solve(), also used by derived time integrators (e.g. a Newton solver):
   *
   * prepare_timestep(): hook prepare_timestep_additional(), modal filter, transport velocity at
   *   t_{n+1}
   * assemble_right_hand_side(): rhs_vector = f, inhomogeneous boundary terms (+ hook
   *   rhs_additional_after_boundary_terms()), explicit convective and source terms, BDF history
   *   terms
   * evaluate_explicit_terms_at_new_time(): explicit convective and source terms at t_{n+1}
   */
  void
  prepare_timestep(VectorType & velocity_np);

  void
  assemble_right_hand_side(VectorType const & velocity_np);

  void
  evaluate_explicit_terms_at_new_time(VectorType const & velocity_np);

  /*
   * Hooks of a derived time integrator (e.g. RANS::TimeIntBDF), empty in ConvDiff:
   *
   * prepare_timestep_additional(): start of prepare_timestep()
   * rhs_additional_after_boundary_terms(): rhs_vector += ..., right after the boundary and
   *   right-hand side terms of assemble_right_hand_side()
   * rhs_additional_before_solve(): rhs_vector += ..., in do_timestep_solve() after
   *   assemble_right_hand_side()
   * postprocess_solution_np_additional(): in do_timestep_solve() after the linear solve
   */
  virtual void
  prepare_timestep_additional();

  virtual void
  rhs_additional_after_boundary_terms();

  virtual void
  rhs_additional_before_solve(VectorType const & velocity_np);

  virtual void
  postprocess_solution_np_additional();

  bool
  print_solver_info() const final;

private:

  void
  read_restart_vectors(boost::archive::binary_iarchive & ia) final;

  void
  write_restart_vectors(boost::archive::binary_oarchive & oa) const final;

  void
  postprocessing() const final;

protected:
  std::shared_ptr<Operator<dim, Number>> pde_operator;

  Parameters const & param;

  unsigned int const refine_steps_time;

  double const cfl;

  // solution vectors
  BlockVectorType              solution_np;
  std::vector<BlockVectorType> solution;

  std::vector<BlockVectorType> vec_convective_term;
  BlockVectorType              convective_term_np;

  std::vector<BlockVectorType> vec_source_term;
  BlockVectorType              source_term_np;
  BlockVectorType rhs_vector;

  // numerical velocity field
  std::vector<VectorType const *> velocities;
  std::vector<double>             times;

  // iteration counts
  std::pair<unsigned int /* calls */, unsigned long long /* iteration counts */> iterations;

  // postprocessor
  std::shared_ptr<PostProcessorInterface<Number>> postprocessor;

  // This object allows to access utility functions needed for ALE
  std::shared_ptr<HelpersALE<dim, Number> const> helpers_ale;

private:
  // ALE
  VectorType              grid_velocity;
  std::vector<VectorType> vec_grid_coordinates;
  VectorType              grid_coordinates_np;
};

} // namespace ConvDiff
} // namespace ExaDG

#endif /* INCLUDE_CONVECTION_DIFFUSION_TIME_INT_BDF_H_ */
