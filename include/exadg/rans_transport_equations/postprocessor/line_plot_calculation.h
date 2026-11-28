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

#ifndef INCLUDE_EXADG_RANS_TRANSPORT_EQUATIONS_POSTPROCESSOR_LINE_PLOT_CALCULATION_H_
#define INCLUDE_EXADG_RANS_TRANSPORT_EQUATIONS_POSTPROCESSOR_LINE_PLOT_CALCULATION_H_

// deal.II
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/lac/la_parallel_block_vector.h>

// ExaDG
#include <exadg/rans_transport_equations/postprocessor/line_plot_data.h>

namespace ExaDG
{
namespace RANS
{
/*
 *  Evaluate quantities along lines.
 *
 *  Assumptions/Restrictions:
 *
 *   - straight lines, points are distributed equidistantly along the line
 *
 *   - no statistical averaging, instantaneous quantities are calculated
 */
template<int dim, typename Number>
class LinePlotCalculator
{
public:
  typedef dealii::LinearAlgebra::distributed::Vector<Number> VectorType;
  typedef dealii::LinearAlgebra::distributed::BlockVector<Number> BlockVectorType;

  LinePlotCalculator(MPI_Comm const & comm);

  void
  setup(dealii::DoFHandler<dim> const & dof_handler_in,
        dealii::DoFHandler<dim> const & dof_handler_eddy_viscosity_in,
        dealii::Mapping<dim> const &    mapping_in,
        LinePlotData<dim> const &       line_plot_data_in);

  void
  evaluate(BlockVectorType const & solution,
           VectorType const & eddy_viscosity) const;

  TimeControl time_control;

private:
  MPI_Comm const mpi_comm;

  mutable bool clear_files;

  dealii::SmartPointer<dealii::DoFHandler<dim> const> dof_handler;
  dealii::SmartPointer<dealii::DoFHandler<dim> const> dof_handler_eddy_viscosity;
  dealii::SmartPointer<dealii::Mapping<dim> const>    mapping;

  LinePlotData<dim> data;
};

} // namespace RANS
} // namespace ExaDG

#endif /* INCLUDE_EXADG_INCOMPRESSIBLE_NAVIER_STOKES_POSTPROCESSOR_LINE_PLOT_CALCULATION_H_ */
