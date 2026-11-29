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

#ifndef INCLUDE_EXADG_RANS_TRANSPORT_EQUATIONS_SPATIAL_DISCRETIZATION_OPERATORS_COMBINED_OPERATOR_H_
#define INCLUDE_EXADG_RANS_TRANSPORT_EQUATIONS_SPATIAL_DISCRETIZATION_OPERATORS_COMBINED_OPERATOR_H_

// C/C++
#include <map>
#include <functional>
#include <vector>

// ExaDG
#include <exadg/convection_diffusion/spatial_discretization/operators/combined_operator.h>

namespace ExaDG
{
namespace RANS
{
/*
 * Combined operator (mass, convection, diffusion) of one RANS transport variable: the ConvDiff
 * operator plus the CellDirichlet boundary condition, i.e. the penalty lambda (u - g) v in the
 * cells with a face on a CellDirichlet boundary (the face itself is zero flux), lambda =
 * cell_dirichlet_penalty_factor / dt set every time step by RANS::Operator.
 */
template<int dim, typename Number>
class CombinedOperator : public ConvDiff::CombinedOperator<dim, Number>
{
private:
  typedef ConvDiff::CombinedOperator<dim, Number> Base;

  typedef dealii::LinearAlgebra::distributed::Vector<Number> VectorType;
  typedef dealii::VectorizedArray<Number>                    scalar;
  typedef CellIntegrator<dim, 1, Number>                     IntegratorCell;

public:
  CombinedOperator();

  // penalty lambda = cell_dirichlet_penalty_factor / dt of the current time step
  void
  set_cell_dirichlet_penalty(double const penalty);

  // dst += lambda (g(t), v) on the CellDirichlet cells (right-hand side part of the penalty; the
  // part lambda (u, v) is the cell reaction term of ConvDiff::CombinedOperator); t = time of the
  // last set_time()
  void
  rhs_add_cell_dirichlet(VectorType & dst) const;

  /*
   * Enrichment of RANS variables: the molecular diffusion is switched off on the cells for which
   * is_without_diffusion(global active cell index) is true (enriched wall cells) and on their
   * faces; there it is part of the enriched turbulence terms
   * (TurbulenceSourceOperator::evaluate_add_enriched)
   */
  void
  set_cells_without_diffusion(
    std::function<bool(dealii::types::global_cell_index)> const & is_without_diffusion);

  // CellDirichlet boundaries of this transport variable (before initialize())
  void
  set_cell_dirichlet_boundaries(
    std::map<dealii::types::boundary_id, std::shared_ptr<dealii::Function<dim>>> const & cell_dirichlet_bc_in);

protected:
  // CellDirichlet cells from the boundary conditions (end of initialize())
  void
  initialize_additional() override;

  // cell reaction term: lambda on the CellDirichlet cells, 0 elsewhere
  bool
  has_cell_reaction() const override;

  scalar
  cell_reaction_coefficient(unsigned int const cell) const override;

  // cells without diffusion: the cells of set_cells_without_diffusion()
  bool
  has_cells_without_diffusion() const override;

  bool
  is_cell_without_diffusion(dealii::types::global_cell_index const index) const override;

private:
  // fills cell_dirichlet_mask(_per_id) from the CellDirichlet boundaries of operator_data.bc
  void
  setup_cell_dirichlet();

  // cell loop of rhs_add_cell_dirichlet(): + lambda (g, v) on the CellDirichlet cells
  void
  cell_loop_rhs_cell_dirichlet(dealii::MatrixFree<dim, Number> const &       matrix_free,
                               VectorType &                                  dst,
                               VectorType const &                            src,
                               std::pair<unsigned int, unsigned int> const & range) const;

  // lambda = cell_dirichlet_penalty_factor / dt
  double cell_dirichlet_penalty;

  // per cell batch: 1 in the SIMD lanes of the CellDirichlet cells, 0 elsewhere (empty: this
  // operator has no CellDirichlet boundary)
  std::vector<scalar> cell_dirichlet_mask;

  // the same mask per CellDirichlet boundary ID (which function g is imposed in which cell)
  std::map<dealii::types::boundary_id, std::vector<scalar>> cell_dirichlet_mask_per_id;
  // enrichment of RANS variables: true for the cells without molecular diffusion (enriched wall
  // cells); empty: diffusion on all cells
  std::function<bool(dealii::types::global_cell_index)> cells_without_diffusion;
  // CellDirichlet functions of this transport variable (empty: no CellDirichlet boundary)
  std::map<dealii::types::boundary_id, std::shared_ptr<dealii::Function<dim>>> cell_dirichlet_bc;
};

} // namespace RANS
} // namespace ExaDG

#endif /* INCLUDE_EXADG_RANS_TRANSPORT_EQUATIONS_SPATIAL_DISCRETIZATION_OPERATORS_COMBINED_OPERATOR_H_ */
