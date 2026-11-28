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

#ifndef INCLUDE_EXADG_RANS_TRANSPORT_EQUATIONS_POSTPROCESSOR_POSTPROCESSOR_H_
#define INCLUDE_EXADG_RANS_TRANSPORT_EQUATIONS_POSTPROCESSOR_POSTPROCESSOR_H_

// ExaDG
#include <exadg/convection_diffusion/postprocessor/postprocessor.h>
#include <exadg/rans_transport_equations/postprocessor/line_plot_calculation.h>
#include <exadg/rans_transport_equations/postprocessor/line_plot_data.h>
#include <exadg/rans_transport_equations/spatial_discretization/operator.h>

namespace ExaDG
{
namespace RANS
{
// VTU output of the RANS transport equations: ConvDiff output plus the eddy viscosity
struct OutputData : public ConvDiff::OutputData
{
  OutputData() : write_eddy_viscosity(false)
  {
  }

  void
  print(dealii::ConditionalOStream & pcout, bool unsteady)
  {
    ConvDiff::OutputData::print(pcout, unsteady);

    print_parameter(pcout, "Write eddy viscosity", write_eddy_viscosity);
  }

  // write the eddy viscosity as an additional VTU field
  bool write_eddy_viscosity;
};

template<int dim>
struct PostProcessorData
{
  PostProcessorData()
  {
  }

  OutputData                output_data;
  ErrorCalculationData<dim> error_data;
  LinePlotData<dim>         line_plot_data;
};

/*
 * Postprocessor of the RANS transport equations: the ConvDiff postprocessor (errors, VTU output)
 * plus the names of the RANS variables (tke, omega, ln_...), the eddy viscosity as VTU field and
 * the line plots of the RANS variables and the eddy viscosity.
 */
template<int dim, typename Number>
class PostProcessor : public ConvDiff::PostProcessor<dim, Number>
{
private:
  typedef ConvDiff::PostProcessor<dim, Number> Base;

  typedef typename Base::VectorType      VectorType;
  typedef typename Base::BlockVectorType BlockVectorType;

public:
  PostProcessor(PostProcessorData<dim> const & pp_data, MPI_Comm const & mpi_comm);

  // pde_operator has to be a RANS::Operator
  void
  setup(ConvDiff::Operator<dim, Number> const & pde_operator) override;

  void
  setup_after_coarsening_and_refinement() override;

protected:
  // tke / epsilon / omega, with "ln_" for logarithmic variables (otherwise the ConvDiff names)
  std::vector<std::string>
  get_solution_names(unsigned int const n_blocks) const override;

  // eddy viscosity (write_eddy_viscosity)
  void
  add_additional_fields(
    std::vector<dealii::SmartPointer<SolutionField<dim, Number>>> & fields) override;

  // line plots
  void
  do_postprocessing_additional(BlockVectorType const & solution,
                               double const            time,
                               types::time_step const  time_step_number) override;

private:
  // ConvDiff part of the data (output data without write_eddy_viscosity, error data)
  static ConvDiff::PostProcessorData<dim>
  get_conv_diff_data(PostProcessorData<dim> const & pp_data);

  void
  initialize_additional_fields();

  void
  invalidate_additional_fields();

  PostProcessorData<dim> pp_data;

  // operator of the RANS transport equations (set in setup())
  dealii::SmartPointer<Operator<dim, Number> const> rans_operator;

  SolutionField<dim, Number> eddy_viscosity;

  // eddy viscosity for the line plots
  VectorType nu_t;

  std::shared_ptr<LinePlotCalculator<dim, Number>> line_plot_calculator;
};

} // namespace RANS
} // namespace ExaDG

#endif /* INCLUDE_EXADG_RANS_TRANSPORT_EQUATIONS_POSTPROCESSOR_POSTPROCESSOR_H_ */
