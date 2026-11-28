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

#ifndef INCLUDE_EXADG_CONVECTION_DIFFUSION_POSTPROCESSOR_POSTPROCESSOR_H_
#define INCLUDE_EXADG_CONVECTION_DIFFUSION_POSTPROCESSOR_POSTPROCESSOR_H_

// deal.II
#include <deal.II/lac/la_parallel_vector.h>

// ExaDG
#include <exadg/convection_diffusion/postprocessor/output_generator.h>
#include <exadg/convection_diffusion/postprocessor/postprocessor_base.h>
#include <exadg/convection_diffusion/spatial_discretization/operator.h>
#include <exadg/convection_diffusion/user_interface/analytical_solution.h>
#include <exadg/postprocessor/error_calculation.h>
#include <exadg/postprocessor/output_data_base.h>

namespace ExaDG
{
namespace ConvDiff
{
template<int dim>
struct PostProcessorData
{
  PostProcessorData()
  {
  }

  OutputData                output_data;
  ErrorCalculationData<dim> error_data;
};

template<int dim, typename Number>
class PostProcessor : public PostProcessorBase<dim, Number>
{
protected:
  typedef PostProcessorBase<dim, Number> Base;

  typedef typename Base::VectorType      VectorType;
  typedef typename Base::BlockVectorType BlockVectorType;

public:
  PostProcessor(PostProcessorData<dim> const & pp_data, MPI_Comm const & mpi_comm);

  void
  setup(Operator<dim, Number> const & pde_operator) override;

  void
  setup_after_coarsening_and_refinement() override;

  void
  do_postprocessing(BlockVectorType const & solution,
                    double const            time             = 0.0,
                    types::time_step const  time_step_number = numbers::steady_timestep) override;

protected:
  MPI_Comm const mpi_comm;

  /*
   * Hooks of a derived postprocessor (e.g. RANS::PostProcessor):
   *
   * get_solution_names(): name of each block in the VTU output (ConvDiff: "solution",
   *   "solution_0", ...)
   * add_additional_fields(): additional VTU fields, start of do_postprocessing()
   * do_postprocessing_additional(): end of do_postprocessing()
   */
  virtual std::vector<std::string>
  get_solution_names(unsigned int const n_blocks) const;

  virtual void
  add_additional_fields(std::vector<dealii::SmartPointer<SolutionField<dim, Number>>> & fields);

  virtual void
  do_postprocessing_additional(BlockVectorType const & solution,
                               double const            time,
                               types::time_step const  time_step_number);

private:
  PostProcessorData<dim> pp_data;

  OutputGenerator<dim, Number>                               output_generator;
  std::vector<std::shared_ptr<ErrorCalculator<dim, Number>>> error_calculators;
};

} // namespace ConvDiff
} // namespace ExaDG

#endif /* INCLUDE_EXADG_CONVECTION_DIFFUSION_POSTPROCESSOR_POSTPROCESSOR_H_ */
