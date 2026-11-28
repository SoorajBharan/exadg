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
#include <exadg/rans_transport_equations/postprocessor/postprocessor.h>

namespace ExaDG
{
namespace RANS
{
template<int dim, typename Number>
ConvDiff::PostProcessorData<dim>
PostProcessor<dim, Number>::get_conv_diff_data(PostProcessorData<dim> const & pp_data_in)
{
  ConvDiff::PostProcessorData<dim> conv_diff_data;
  conv_diff_data.output_data = pp_data_in.output_data;
  conv_diff_data.error_data  = pp_data_in.error_data;
  return conv_diff_data;
}

template<int dim, typename Number>
PostProcessor<dim, Number>::PostProcessor(PostProcessorData<dim> const & pp_data_in,
                                          MPI_Comm const &               mpi_comm_in)
  : Base(get_conv_diff_data(pp_data_in), mpi_comm_in),
    pp_data(pp_data_in),
    line_plot_calculator(std::make_shared<LinePlotCalculator<dim, Number>>(mpi_comm_in))
{
}

template<int dim, typename Number>
void
PostProcessor<dim, Number>::setup(ConvDiff::Operator<dim, Number> const & pde_operator)
{
  // errors and VTU output
  Base::setup(pde_operator);

  rans_operator = dynamic_cast<Operator<dim, Number> const *>(&pde_operator);
  AssertThrow(rans_operator != nullptr,
              dealii::ExcMessage("RANS::PostProcessor: the operator is not a RANS::Operator."));

  line_plot_calculator->setup(pde_operator.get_dof_handler(),
                              rans_operator->get_dof_handler_eddy_viscosity(),
                              *pde_operator.get_mapping(),
                              pp_data.line_plot_data);

  initialize_additional_fields();

  rans_operator->initialize_dof_vector_eddy_viscosity(nu_t);
}

template<int dim, typename Number>
void
PostProcessor<dim, Number>::setup_after_coarsening_and_refinement()
{
  Base::setup_after_coarsening_and_refinement();

  initialize_additional_fields();

  rans_operator->initialize_dof_vector_eddy_viscosity(nu_t);
}

template<int dim, typename Number>
std::vector<std::string>
PostProcessor<dim, Number>::get_solution_names(unsigned int const n_blocks) const
{
  TurbulenceModelData const & turbulence_model_data = rans_operator->get_turbulence_model_data();

  std::vector<std::string> variable_names;

  if(turbulence_model_data.turbulence_model == TurbulenceEddyViscosityModel::StandardKEpsilon)
    variable_names = {"tke", "epsilon"};
  else if(turbulence_model_data.turbulence_model ==
            TurbulenceEddyViscosityModel::StandardKOmega1988 or
          turbulence_model_data.turbulence_model ==
            TurbulenceEddyViscosityModel::StandardKOmega2006)
    variable_names = {"tke", "omega"};

  // e.g. with enrichment blocks (n_blocks larger): the ConvDiff names
  if(variable_names.size() != n_blocks)
    return Base::get_solution_names(n_blocks);

  std::vector<std::string> names(n_blocks);
  for(unsigned int b = 0; b < n_blocks; ++b)
  {
    bool const logarithmic = b < turbulence_model_data.positivity_preserving_limiter.size() and
                             turbulence_model_data.positivity_preserving_limiter[b] ==
                               PositivityPreservingLimiter::LogarithmicTransportVariable;

    names[b] = (logarithmic ? "ln_" : "") + variable_names[b];
  }

  return names;
}

template<int dim, typename Number>
void
PostProcessor<dim, Number>::add_additional_fields(
  std::vector<dealii::SmartPointer<SolutionField<dim, Number>>> & fields)
{
  Base::add_additional_fields(fields);

  invalidate_additional_fields();

  if(pp_data.output_data.write_eddy_viscosity)
  {
    eddy_viscosity.evaluate(nu_t);
    fields.push_back(&eddy_viscosity);
  }
}

template<int dim, typename Number>
void
PostProcessor<dim, Number>::do_postprocessing_additional(BlockVectorType const & solution,
                                                         double const            time,
                                                         types::time_step const  time_step_number)
{
  Base::do_postprocessing_additional(solution, time, time_step_number);

  if(line_plot_calculator->time_control.needs_evaluation(time, time_step_number))
  {
    rans_operator->get_eddy_viscosity(nu_t);

    line_plot_calculator->evaluate(solution, nu_t);
  }
}

template<int dim, typename Number>
void
PostProcessor<dim, Number>::initialize_additional_fields()
{
  if(pp_data.output_data.write_eddy_viscosity)
  {
    eddy_viscosity.type              = SolutionFieldType::scalar;
    eddy_viscosity.name              = "eddy_viscosity";
    eddy_viscosity.dof_handler       = &rans_operator->get_dof_handler_eddy_viscosity();
    eddy_viscosity.initialize_vector = [&](VectorType & dst) {
      rans_operator->initialize_dof_vector_eddy_viscosity(dst);
    };
    eddy_viscosity.recompute_solution_field = [&](VectorType & dst, VectorType const & /*src*/) {
      rans_operator->get_eddy_viscosity(dst);
    };

    eddy_viscosity.reinit();
  }
}

template<int dim, typename Number>
void
PostProcessor<dim, Number>::invalidate_additional_fields()
{
  eddy_viscosity.invalidate();
}

template class PostProcessor<2, float>;
template class PostProcessor<3, float>;

template class PostProcessor<2, double>;
template class PostProcessor<3, double>;

} // namespace RANS
} // namespace ExaDG
