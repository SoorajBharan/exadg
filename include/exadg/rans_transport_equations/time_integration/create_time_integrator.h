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

#ifndef INCLUDE_EXADG_RANS_TRANSPORT_EQUATIONS_TIME_INTEGRATION_CREATE_TIME_INTEGRATOR_H_
#define INCLUDE_EXADG_RANS_TRANSPORT_EQUATIONS_TIME_INTEGRATION_CREATE_TIME_INTEGRATOR_H_

// ExaDG
#include <exadg/rans_transport_equations/time_integration/time_int_bdf_newton.h>
#include <exadg/convection_diffusion/user_interface/parameters.h>
#include <exadg/rans_transport_equations/time_integration/time_int_bdf.h>
#include <exadg/rans_transport_equations/user_interface/parameters.h>

namespace ExaDG
{
namespace RANS
{
/*
 * Time integrator of the RANS transport equations: BDF with a linear solve per time step
 * (RANS::TimeIntBDF) or with a Newton solver (NonlinearSolver::Newton). Only BDF is implemented
 * (checked in RANS::Operator::setup_operators_additional()).
 */
template<int dim, typename Number>
std::shared_ptr<TimeIntBase>
create_time_integrator(std::shared_ptr<Operator<dim, Number>>                    pde_operator,
                       std::shared_ptr<HelpersALE<dim, Number> const>            helpers_ale,
                       std::shared_ptr<ConvDiff::PostProcessorInterface<Number>> postprocessor,
                       Parameters const &                              parameters,
                       MPI_Comm const &                                          mpi_comm,
                       bool const                                                is_test)
{
  std::shared_ptr<TimeIntBase> time_integrator;

  AssertThrow(parameters.temporal_discretization == ConvDiff::TemporalDiscretization::BDF,
              dealii::ExcMessage("RANS: only BDF time integration is implemented."));

  if(parameters.nonlinear_solver == NonlinearSolver::Newton)
  {
    time_integrator = std::make_shared<TimeIntBDFNewton<dim, Number>>(
      pde_operator, helpers_ale, postprocessor, parameters, mpi_comm, is_test);
  }
  else
  {
    time_integrator = std::make_shared<TimeIntBDF<dim, Number>>(
      pde_operator, helpers_ale, postprocessor, parameters, mpi_comm, is_test);
  }

  return time_integrator;
}

} // namespace RANS
} // namespace ExaDG

#endif /* INCLUDE_EXADG_RANS_TRANSPORT_EQUATIONS_TIME_INTEGRATION_CREATE_TIME_INTEGRATOR_H_ */
