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

// ExaDG
#include <exadg/convection_diffusion/user_interface/parameters.h>
#include <exadg/rans_transport_equations/user_interface/parameters.h>
#include <exadg/rans_transport_equations/time_integration/time_int_bdf.h>

namespace ExaDG
{
namespace RANS
{
template<int dim, typename Number>
TimeIntBDF<dim, Number>::TimeIntBDF(
  std::shared_ptr<Operator<dim, Number>>                    operator_in,
  std::shared_ptr<HelpersALE<dim, Number> const>            helpers_ale_in,
  std::shared_ptr<ConvDiff::PostProcessorInterface<Number>> postprocessor_in,
  Parameters const &                              param_in,
  MPI_Comm const &                                          mpi_comm_in,
  bool const                                                is_test_in)
  : ConvDiff::TimeIntBDF<dim, Number>(operator_in,
                                      helpers_ale_in,
                                      postprocessor_in,
                                      param_in,
                                      mpi_comm_in,
                                      is_test_in),
    rans_operator(operator_in),
    rans_param(param_in)
{
  AssertThrow(param_in.turbulence_model_data.is_active,
              dealii::ExcMessage("RANS::TimeIntBDF: turbulence model is not active."));
}

template<int dim, typename Number>
void
TimeIntBDF<dim, Number>::prepare_timestep_additional()
{
  AssertThrow(this->velocities.size() > 0 and this->velocities[0] != nullptr,
              dealii::ExcMessage("Velocity must be set (via set_velocities_and_times) before "
                                 "do_timestep_solve() can update eddy viscosity."));

  // stored (nodal) eddy viscosity of the previous time step, used outside the transport
  // equations (coupling to the flow solver, postprocessing)
  rans_operator->update_eddy_viscosity(this->solution[0], this->velocities[0]);
}

template<int dim, typename Number>
void
TimeIntBDF<dim, Number>::rhs_additional_after_boundary_terms()
{
  // CellDirichlet boundaries: + lambda (g(t_{n+1}), v) on the adjacent cells (lambda set by
  // update_time_step_size() in assemble_right_hand_side())
  rans_operator->rhs_add_cell_dirichlet(this->rhs_vector);
}

template<int dim, typename Number>
void
TimeIntBDF<dim, Number>::rhs_additional_before_solve(VectorType const & velocity_np)
{
  // turbulence terms: Explicit terms and linearization of the Implicit terms at the previous time
  // step Q^n = solution[0]
  rans_operator->rhs_add_turbulence(this->rhs_vector,
                                    this->solution[0],
                                    this->get_time(),
                                    this->get_next_time(),
                                    &velocity_np);
}

template<int dim, typename Number>
void
TimeIntBDF<dim, Number>::postprocess_solution_np_additional()
{
  rans_operator->enforce_positivity(this->solution_np);
}

template<int dim, typename Number>
void
TimeIntBDF<dim, Number>::update_enrichment_space(std::function<void()> const & update_psi)
{
  // explicit-term histories that exist in this setup (not initialized: no blocks)
  std::vector<BlockVectorType *> histories;
  for(auto & vector : this->vec_convective_term)
    if(vector.n_blocks() > 0)
      histories.push_back(&vector);
  for(auto & vector : this->vec_source_term)
    if(vector.n_blocks() > 0)
      histories.push_back(&vector);

  // (1) tested with the old psi -> fields (old block inverse mass)
  for(BlockVectorType * history : histories)
    rans_operator->apply_inverse_mass_operator(*history, *history);

  // (2) k criterion with k of Q^n, then the new psi and new block inverse mass
  set_enrichment_turbulent_kinetic_energy();
  update_psi();

  // (3) first call (u_tau of the fluid known for the first time): all stored solutions start
  //     from the wall law on the enriched cells (no jump of W in the first time steps);
  //     afterwards: projection onto the space with the new psi
  if(not enrichment_initialized)
  {
    for(unsigned int i = 0; i < this->solution.size(); ++i)
      rans_operator->initialize_enrichment(this->solution[i]);
    enrichment_initialized = true;
  }
  else
  {
    for(unsigned int i = 0; i < this->solution.size(); ++i)
      rans_operator->project_enrichment_history(this->solution[i]);
  }
  for(BlockVectorType * history : histories)
    rans_operator->project_enrichment_history(*history);

  // (4) fields -> tested with the new psi (new block mass)
  BlockVectorType field;
  rans_operator->initialize_dof_vector(field);
  for(BlockVectorType * history : histories)
  {
    field = *history;
    rans_operator->apply_mass_operator(*history, field);
  }
}

template<int dim, typename Number>
void
TimeIntBDF<dim, Number>::set_enrichment_turbulent_kinetic_energy() const
{
  rans_operator->set_enrichment_turbulent_kinetic_energy(this->solution[0]);
}

template class TimeIntBDF<2, float>;
template class TimeIntBDF<2, double>;

template class TimeIntBDF<3, float>;
template class TimeIntBDF<3, double>;

} // namespace RANS
} // namespace ExaDG
