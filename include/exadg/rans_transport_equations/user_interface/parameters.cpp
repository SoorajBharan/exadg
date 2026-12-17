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
#include <exadg/rans_transport_equations/user_interface/parameters.h>
#include <exadg/utilities/print_functions.h>

namespace ExaDG
{
namespace RANS
{
Parameters::Parameters()
  : ConvDiff::Parameters(),
    treatment_of_variable_viscosity(TreatmentOfVariableViscosity::Undefined),
    treatment_of_production(TreatmentOfProduction::Undefined),
    treatment_of_dissipation(TreatmentOfDissipation::Undefined),
    treatment_of_cross_diffusion(TreatmentOfCrossDiffusion::Undefined),
    treatment_of_square_gradient(TreatmentOfSquareGradient::Undefined),
    nonlinear_solver(NonlinearSolver::LinearlyImplicit),
    newton_solver_data(Newton::SolverData(100, 1.e-12, 1.e-4)),
    preconditioner_update_tolerance(0.2),
    preconditioner_update_max_time_steps(10),
    newton_damping(false),
    newton_solver_max_increment_ln(0.0),
    newton_diagnostics(true),
    cell_dirichlet_penalty_factor(1.0e6),
    use_analytical_velocity(false),
    use_analytical_velocity_gradient(false),
    use_analytical_eddy_viscosity(false)
{
}

void
Parameters::check() const
{
  ConvDiff::Parameters::check();

  // MATHEMATICAL MODEL
  if(turbulence_model_data.is_active)
    AssertThrow(number_of_transport_variables == 2,
                dealii::ExcMessage("The turbulence models are two-equation models: set number_of_transport_variables = 2."));

  // TURBULENCE
  if(turbulence_model_data.is_active)
  {
    AssertThrow(treatment_of_variable_viscosity != TreatmentOfVariableViscosity::Undefined,
                dealii::ExcMessage("Parameter must be defined."));
    AssertThrow(treatment_of_production != TreatmentOfProduction::Undefined,
                dealii::ExcMessage("Parameter treatment_of_production must be defined."));
    AssertThrow(treatment_of_dissipation != TreatmentOfDissipation::Undefined,
                dealii::ExcMessage("Parameter treatment_of_dissipation must be defined."));
    AssertThrow(treatment_of_cross_diffusion != TreatmentOfCrossDiffusion::Undefined,
                dealii::ExcMessage("Parameter treatment_of_cross_diffusion must be defined."));
    AssertThrow(treatment_of_square_gradient != TreatmentOfSquareGradient::Undefined,
                dealii::ExcMessage("Parameter treatment_of_square_gradient must be defined."));
    AssertThrow(turbulence_model_data.positivity_preserving_limiter.size() ==
                  number_of_transport_variables,
                dealii::ExcMessage("Turbulence model: specify one positivity_preserving_limiter per transport variable."));

    if(turbulence_model_data.frozen_eddy_viscosity_logarithmic_k)
    {
      AssertThrow(turbulence_model_data.turbulence_model ==
                    TurbulenceEddyViscosityModel::StandardKOmega1988,
                  dealii::ExcMessage("frozen_eddy_viscosity_logarithmic_k is implemented for the k-omega 1988 model only."));
      AssertThrow(turbulence_model_data.positivity_preserving_limiter[0] ==
                    PositivityPreservingLimiter::LogarithmicTransportVariable,
                  dealii::ExcMessage("frozen_eddy_viscosity_logarithmic_k needs k as LogarithmicTransportVariable (ln k)."));
      AssertThrow(nonlinear_solver == NonlinearSolver::Newton,
                  dealii::ExcMessage("frozen_eddy_viscosity_logarithmic_k needs the Newton solver (NonlinearSolver::Newton)."));
      AssertThrow(not turbulence_model_data.omega_enrichment,
                  dealii::ExcMessage("frozen_eddy_viscosity_logarithmic_k is not implemented with the enrichment of omega."));
    }

    AssertThrow(turbulence_model_data.turbulence_data_base != nullptr,
                dealii::ExcMessage("Turbulence model: call initialize_and_set_turbulence_coefficients()."));
  }

  // NONLINEAR SOLVER
  AssertThrow(nonlinear_solver != NonlinearSolver::Undefined,
              dealii::ExcMessage("Parameter must be defined."));

  if(nonlinear_solver == NonlinearSolver::Newton)
  {
    AssertThrow(problem_type == ConvDiff::ProblemType::Unsteady and
                  temporal_discretization == ConvDiff::TemporalDiscretization::BDF,
                dealii::ExcMessage("The Newton solver is only implemented for BDF time stepping."));
    AssertThrow(newton_solver_max_increment_ln >= 0.0,
                dealii::ExcMessage("newton_solver_max_increment_ln must not be negative (0: off)."));
  }

  // CELL DIRICHLET
  AssertThrow(cell_dirichlet_penalty_factor > 0.0,
              dealii::ExcMessage("cell_dirichlet_penalty_factor must be positive."));

  if(use_analytical_velocity)
    AssertThrow(analytical_velocity_field and store_analytical_velocity_in_dof_vector,
                dealii::ExcMessage("exact_velocity_for_rans needs analytical_velocity_field = true."));
}

void
Parameters::print_parameters_after_spatial_discretization(
  dealii::ConditionalOStream const & pcout) const
{
  // last line of the spatial discretization section
  print_parameter(pcout, "Cell Dirichlet penalty factor", cell_dirichlet_penalty_factor);

  // TURBULENCE
  if(turbulence_model_data.is_active)
  {
    turbulence_model_data.print(pcout);
    print_parameter(pcout, "Treatment of variable viscosity", treatment_of_variable_viscosity);
    print_parameter(pcout, "Treatment of production term", treatment_of_production);
    print_parameter(pcout, "Treatment of dissipation term", treatment_of_dissipation);
    print_parameter(pcout, "Treatment of cross-diffusion term", treatment_of_cross_diffusion);
    print_parameter(pcout, "Treatment of square gradient term", treatment_of_square_gradient);

    print_parameter(pcout, "Exact velocity for RANS (test)", use_analytical_velocity);
    print_parameter(pcout, "Exact velocity gradient in RANS terms (test)", use_analytical_velocity_gradient);
    print_parameter(pcout, "Exact eddy viscosity for fluid (test)", use_analytical_eddy_viscosity);
  }
}

void
Parameters::print_parameters_nonlinear_solver(dealii::ConditionalOStream const & pcout) const
{
  print_parameter(pcout, "Nonlinear solver", nonlinear_solver);

  if(nonlinear_solver == NonlinearSolver::Newton)
  {
    newton_solver_data.print(pcout);
    print_parameter(pcout, "Preconditioner update tolerance", preconditioner_update_tolerance);
    print_parameter(pcout,
                    "Preconditioner update max time steps",
                    preconditioner_update_max_time_steps);
    print_parameter(pcout, "Newton damping", newton_damping);
    print_parameter(pcout, "Newton maximum log increment", newton_solver_max_increment_ln);
    print_parameter(pcout, "Newton diagnostics (debug)", newton_diagnostics);
  }
}

} // namespace RANS
} // namespace ExaDG
