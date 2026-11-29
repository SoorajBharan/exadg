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

#ifndef INCLUDE_EXADG_RANS_TRANSPORT_EQUATIONS_TIME_INTEGRATION_TIME_INT_BDF_H_
#define INCLUDE_EXADG_RANS_TRANSPORT_EQUATIONS_TIME_INTEGRATION_TIME_INT_BDF_H_

#include <functional>

// ExaDG
#include <exadg/convection_diffusion/time_integration/time_int_bdf.h>
#include <exadg/rans_transport_equations/spatial_discretization/operator.h>
#include <exadg/rans_transport_equations/user_interface/parameters.h>

namespace ExaDG
{
namespace RANS
{
/*
 * BDF time integration of the RANS transport equations (linear solve per time step): the ConvDiff
 * BDF scheme plus the RANS parts in its hooks (eddy viscosity of the previous time step,
 * CellDirichlet boundaries, turbulence terms, positivity of the transport variables).
 */
template<int dim, typename Number>
class TimeIntBDF : public ConvDiff::TimeIntBDF<dim, Number>
{
public:
  using VectorType      = typename ConvDiff::TimeIntBDF<dim, Number>::VectorType;
  using BlockVectorType = typename ConvDiff::TimeIntBDF<dim, Number>::BlockVectorType;

  TimeIntBDF(std::shared_ptr<Operator<dim, Number>>                    operator_in,
             std::shared_ptr<HelpersALE<dim, Number> const>            helpers_ale_in,
             std::shared_ptr<ConvDiff::PostProcessorInterface<Number>> postprocessor_in,
             Parameters const &                              param_in,
             MPI_Comm const &                                          mpi_comm_in,
             bool const                                                is_test_in);

  /*
   * Enrichment of RANS variables: new enrichment space (new psi from the new u_tau) at the
   * beginning of a time step. The stored solutions and the explicit-term histories are
   * re-expressed in the new space:
   *   (1) histories (tested with the old psi) -> fields with the old block inverse mass
   *   (2) update_psi(): new psi and new block inverse mass
   *   (3) solutions and history fields: projection onto the new space
   *   (4) history fields -> tested with the new psi (new block mass)
   */
  void
  update_enrichment_space(std::function<void()> const & update_psi);

  // enrichment of RANS variables: k of Q^n to the enrichment (k criterion of the omega enrichment)
  void
  set_enrichment_turbulent_kinetic_energy() const;

protected:
  // stored (nodal) eddy viscosity of the previous time step
  void
  prepare_timestep_additional() override;

  // CellDirichlet boundaries: + lambda (g(t_{n+1}), v) on the adjacent cells
  void
  rhs_additional_after_boundary_terms() override;

  // turbulence terms: Explicit terms and linearization of the Implicit terms at Q^n
  void
  rhs_additional_before_solve(VectorType const & velocity_np) override;

  // positivity of the transport variables after the linear solve
  void
  postprocess_solution_np_additional() override;

  // the operator of the RANS transport equations (the same object as pde_operator of ConvDiff)
  std::shared_ptr<Operator<dim, Number>> rans_operator;

  Parameters const & rans_param;

private:
  // enrichment of RANS variables: false until the initial values of the enrichment are set (first
  // update_enrichment_space())
  bool enrichment_initialized = false;
};

} // namespace RANS
} // namespace ExaDG

#endif /* INCLUDE_EXADG_RANS_TRANSPORT_EQUATIONS_TIME_INTEGRATION_TIME_INT_BDF_H_ */
