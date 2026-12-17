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

#ifndef INCLUDE_EXADG_RANS_TRANSPORT_EQUATIONS_USER_INTERFACE_PARAMETERS_H_
#define INCLUDE_EXADG_RANS_TRANSPORT_EQUATIONS_USER_INTERFACE_PARAMETERS_H_

// C/C++
#include <vector>

// ExaDG
#include <exadg/convection_diffusion/user_interface/parameters.h>
#include <exadg/rans_transport_equations/user_interface/enum_types.h>
#include <exadg/rans_transport_equations/user_interface/turbulence_model_data.h>
#include <exadg/solvers_and_preconditioners/newton/newton_solver_data.h>

namespace ExaDG
{
namespace RANS
{
/*
 * Parameters of the RANS transport equations: the ConvDiff parameters of the transport variables
 * (one block per RANS variable) plus the turbulence model, the treatment of the turbulence terms,
 * the nonlinear solver of the BDF time step and the CellDirichlet penalty.
 */
class Parameters : public ConvDiff::Parameters
{
public:
  // default values
  Parameters();

  // ConvDiff checks plus the RANS checks
  void
  check() const override;

protected:
  // CellDirichlet penalty and turbulence model (after the spatial discretization)
  void
  print_parameters_after_spatial_discretization(
    dealii::ConditionalOStream const & pcout) const override;

  // nonlinear solver of the BDF time step (in the solver section)
  void
  print_parameters_nonlinear_solver(dealii::ConditionalOStream const & pcout) const override;

public:
  /**************************************************************************************/
  /*                                                                                    */
  /*                            Turbulence - eddy viscosity models                      */
  /*                                                                                    */
  /**************************************************************************************/

  TreatmentOfVariableViscosity treatment_of_variable_viscosity;
  TreatmentOfProduction        treatment_of_production;
  TreatmentOfDissipation       treatment_of_dissipation;
  TreatmentOfCrossDiffusion    treatment_of_cross_diffusion;
  TreatmentOfSquareGradient    treatment_of_square_gradient;
  TurbulenceModelData          turbulence_model_data;

  /**************************************************************************************/
  /*                                                                                    */
  /*                                 NONLINEAR SOLVER                                   */
  /*                                                                                    */
  /**************************************************************************************/

  // description: see enum declaration
  NonlinearSolver nonlinear_solver;

  // Newton solver: max_iter, abs_tol and rel_tol of the residual norm
  Newton::SolverData newton_solver_data;

  // Newton solver (Bassi et al. 2014, Eq. 43): the preconditioner is updated if
  // ||dQ^{j+1}|| / ||dQ^j|| >= preconditioner_update_tolerance (slow convergence) or if
  // preconditioner_update_max_time_steps time steps have passed since the last update.
  // Only relevant if update_preconditioner is true.
  double       preconditioner_update_tolerance;
  unsigned int preconditioner_update_max_time_steps;

  // Newton solver: halve the increment until the residual norm decreases (line search)
  bool newton_damping;

  // Newton solver: largest change of a logarithmic transport variable (ln k, ln omega) per Newton
  // iteration; a larger increment is scaled down (step length = this value / max |d ln phi|). 0: off
  double newton_solver_max_increment_ln;

  // debug build only: Newton diagnostics in the log (residual parts, |r| / |Q| per iteration,
  // Jacobian check, growth ratios, wall layer of the enriched variables). Off: no extra cost.
  bool newton_diagnostics;

  // debug build, with newton_diagnostics: x stations of the term balance in the enriched wall cells
  // (every 10th time step); empty: no term balance
  std::vector<double> newton_diagnostics_x_stations;

  /**************************************************************************************/
  /*                                                                                    */
  /*                                  CELL DIRICHLET                                    */
  /*                                                                                    */
  /**************************************************************************************/

  // CellDirichlet boundary condition: penalty lambda = cell_dirichlet_penalty_factor / dt
  // (BDF time step). Large values impose u = g (L2 projection) in the marked cells.
  double cell_dirichlet_penalty_factor;

  bool use_analytical_velocity;

  bool use_analytical_velocity_gradient;

  bool use_analytical_eddy_viscosity;
};

} // namespace RANS
} // namespace ExaDG

#endif /* INCLUDE_EXADG_RANS_TRANSPORT_EQUATIONS_USER_INTERFACE_PARAMETERS_H_ */
