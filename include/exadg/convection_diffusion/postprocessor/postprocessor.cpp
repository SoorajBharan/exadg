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

// deal.II
#include <deal.II/base/exceptions.h>

// ExaDG
#include <exadg/convection_diffusion/postprocessor/postprocessor.h>
#include <exadg/convection_diffusion/user_interface/component_function.h>

namespace ExaDG
{
namespace ConvDiff
{
template<int dim, typename Number>
PostProcessor<dim, Number>::PostProcessor(PostProcessorData<dim> const & pp_data_in,
                                          MPI_Comm const &               mpi_comm_in)
  : mpi_comm(mpi_comm_in), pp_data(pp_data_in), output_generator(mpi_comm_in)
{
}

template<int dim, typename Number>
void
PostProcessor<dim, Number>::setup(Operator<dim, Number> const & pde_operator)
{
  unsigned int const n_blocks = pde_operator.get_n_blocks();

  error_calculators.resize(n_blocks);
  for(unsigned int b = 0; b < n_blocks; ++b)
  {
    ErrorCalculationData<dim> error_data_block = pp_data.error_data;

    error_data_block.analytical_solution =
      get_component_function(pp_data.error_data.analytical_solution, b);

    if(n_blocks > 1)
    {
      error_data_block.name = pp_data.error_data.name + " block " + std::to_string(b);
    }

    error_calculators[b] = std::make_shared<ErrorCalculator<dim, Number>>(mpi_comm);
    error_calculators[b]->setup(pde_operator.get_dof_handler(),
                                *pde_operator.get_mapping(),
                                error_data_block);
  }

  output_generator.setup(pde_operator.get_dof_handler(),
                         *pde_operator.get_mapping(),
                         pp_data.output_data);
}

template<int dim, typename Number>
void
PostProcessor<dim, Number>::setup_after_coarsening_and_refinement()
{
  // nothing to do in ConvDiff
}

template<int dim, typename Number>
void
PostProcessor<dim, Number>::do_postprocessing(BlockVectorType const & solution,
                                              double const            time,
                                              types::time_step const  time_step_number)
{
  // additional VTU fields of a derived postprocessor (e.g. RANS: eddy viscosity)
  std::vector<dealii::SmartPointer<SolutionField<dim, Number>>> additional_fields_vtu;
  add_additional_fields(additional_fields_vtu);

  for(unsigned int b = 0; b < error_calculators.size(); ++b)
  {
    if(error_calculators[b]->time_control.needs_evaluation(time, time_step_number))
      error_calculators[b]->evaluate(solution.block(b),
                                     time,
                                     Utilities::is_unsteady_timestep(time_step_number));
  }

  if(output_generator.time_control.needs_evaluation(time, time_step_number))
    output_generator.evaluate(solution,
                              get_solution_names(solution.n_blocks()),
                              additional_fields_vtu,
                              time,
                              Utilities::is_unsteady_timestep(time_step_number));

  // derived postprocessor (e.g. RANS: line plots)
  do_postprocessing_additional(solution, time, time_step_number);
}

template<int dim, typename Number>
std::vector<std::string>
PostProcessor<dim, Number>::get_solution_names(unsigned int const n_blocks) const
{
  std::vector<std::string> names(n_blocks);

  for(unsigned int b = 0; b < n_blocks; ++b)
  {
    names[b] = (n_blocks == 1) ? "solution" : "solution_" + dealii::Utilities::int_to_string(b);
  }

  return names;
}

template<int dim, typename Number>
void
PostProcessor<dim, Number>::add_additional_fields(
  std::vector<dealii::SmartPointer<SolutionField<dim, Number>>> & fields)
{
  // no additional fields in ConvDiff
  (void)fields;
}

template<int dim, typename Number>
void
PostProcessor<dim, Number>::do_postprocessing_additional(BlockVectorType const & solution,
                                                         double const            time,
                                                         types::time_step const  time_step_number)
{
  // nothing to do in ConvDiff
  (void)solution;
  (void)time;
  (void)time_step_number;
}

template class PostProcessor<2, float>;
template class PostProcessor<3, float>;

template class PostProcessor<2, double>;
template class PostProcessor<3, double>;

} // namespace ConvDiff
} // namespace ExaDG
