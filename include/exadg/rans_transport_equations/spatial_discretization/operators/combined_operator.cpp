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
#include <exadg/functions_and_boundary_conditions/evaluate_functions.h>
#include <exadg/rans_transport_equations/spatial_discretization/operators/combined_operator.h>

namespace ExaDG
{
namespace RANS
{
template<int dim, typename Number>
CombinedOperator<dim, Number>::CombinedOperator() : Base(), cell_dirichlet_penalty(0.0)
{
}

template<int dim, typename Number>
void
CombinedOperator<dim, Number>::set_cell_dirichlet_penalty(double const penalty)
{
  cell_dirichlet_penalty = penalty;
}

template<int dim, typename Number>
void
CombinedOperator<dim, Number>::initialize_additional()
{
  setup_cell_dirichlet();
}

template<int dim, typename Number>
bool
CombinedOperator<dim, Number>::has_cell_reaction() const
{
  return not cell_dirichlet_mask.empty();
}

template<int dim, typename Number>
typename CombinedOperator<dim, Number>::scalar
CombinedOperator<dim, Number>::cell_reaction_coefficient(unsigned int const cell) const
{
  return cell_dirichlet_penalty * cell_dirichlet_mask[cell];
}

template<int dim, typename Number>
void
CombinedOperator<dim, Number>::set_cells_without_diffusion(
  std::function<bool(dealii::types::global_cell_index)> const & is_without_diffusion)
{
  cells_without_diffusion = is_without_diffusion;
}

template<int dim, typename Number>
void
CombinedOperator<dim, Number>::set_cell_dirichlet_boundaries(
  std::map<dealii::types::boundary_id, std::shared_ptr<dealii::Function<dim>>> const &
    cell_dirichlet_bc_in)
{
  cell_dirichlet_bc = cell_dirichlet_bc_in;
}

template<int dim, typename Number>
bool
CombinedOperator<dim, Number>::has_cells_without_diffusion() const
{
  return static_cast<bool>(cells_without_diffusion);
}

template<int dim, typename Number>
bool
CombinedOperator<dim, Number>::is_cell_without_diffusion(
  dealii::types::global_cell_index const index) const
{
  return cells_without_diffusion(index);
}

template<int dim, typename Number>
void
CombinedOperator<dim, Number>::setup_cell_dirichlet()
{
  cell_dirichlet_mask.clear();
  cell_dirichlet_mask_per_id.clear();

  if(cell_dirichlet_bc.empty())
    return;

  dealii::MatrixFree<dim, Number> const & mf   = *this->matrix_free;
  scalar const                            zero = dealii::make_vectorized_array<Number>(0.0);

  // ghost batches included in the size (never marked) so that any cell index is valid
  unsigned int const n_batches = mf.n_cell_batches() + mf.n_ghost_cell_batches();

  cell_dirichlet_mask.assign(n_batches, zero);
  for(auto const & [boundary_id, g] : cell_dirichlet_bc)
  {
    (void)g;
    cell_dirichlet_mask_per_id[boundary_id].assign(n_batches, zero);
  }

  // a cell is marked if one of its faces lies on a CellDirichlet boundary (periodic faces excluded);
  // one boundary ID per cell: the first CellDirichlet face found
  for(unsigned int cell = 0; cell < mf.n_cell_batches(); ++cell)
    for(unsigned int v = 0; v < mf.n_active_entries_per_cell_batch(cell); ++v)
    {
      auto const cell_it = mf.get_cell_iterator(cell, v, this->operator_data.dof_index);

      for(unsigned int const f : cell_it->face_indices())
      {
        if(not cell_it->at_boundary(f) or cell_it->has_periodic_neighbor(f))
          continue;

        auto const it = cell_dirichlet_mask_per_id.find(cell_it->face(f)->boundary_id());
        if(it != cell_dirichlet_mask_per_id.end())
        {
          it->second[cell][v]          = 1.0;
          cell_dirichlet_mask[cell][v] = 1.0;
          break;
        }
      }
    }

  // the penalty needs the values of u in the cell integral (also without the mass term)
  this->integrator_flags.cell_evaluate =
    this->integrator_flags.cell_evaluate | dealii::EvaluationFlags::values;
  this->integrator_flags.cell_integrate =
    this->integrator_flags.cell_integrate | dealii::EvaluationFlags::values;
}

template<int dim, typename Number>
void
CombinedOperator<dim, Number>::rhs_add_cell_dirichlet(VectorType & dst) const
{
  // same decision on all MPI ranks (cell_loop communicates)
  if(cell_dirichlet_bc.empty())
    return;

  AssertThrow(cell_dirichlet_penalty > 0.0,
              dealii::ExcMessage("CellDirichlet: penalty not set (update_time_step_size())."));

  // src is not used by the loop
  VectorType src_dummy;
  src_dummy.reinit(dst);

  this->matrix_free->cell_loop(
    &CombinedOperator<dim, Number>::cell_loop_rhs_cell_dirichlet, this, dst, src_dummy, false);
}

template<int dim, typename Number>
void
CombinedOperator<dim, Number>::cell_loop_rhs_cell_dirichlet(
  dealii::MatrixFree<dim, Number> const &       matrix_free,
  VectorType &                                  dst,
  VectorType const &                            src,
  std::pair<unsigned int, unsigned int> const & range) const
{
  (void)src;

  auto const any_lane = [](scalar const & mask) {
    for(unsigned int v = 0; v < scalar::size(); ++v)
      if(mask[v] != Number(0.0))
        return true;
    return false;
  };

  IntegratorCell integrator(matrix_free,
                            this->operator_data.dof_index,
                            this->operator_data.quad_index);

  for(unsigned int cell = range.first; cell < range.second; ++cell)
  {
    if(not any_lane(cell_dirichlet_mask[cell]))
      continue;

    integrator.reinit(cell);

    for(unsigned int q = 0; q < integrator.n_q_points; ++q)
    {
      scalar g_value = dealii::make_vectorized_array<Number>(0.0);

      for(auto const & [boundary_id, g] : cell_dirichlet_bc)
      {
        scalar const mask_id = cell_dirichlet_mask_per_id.find(boundary_id)->second[cell];

        if(any_lane(mask_id))
          g_value += mask_id * FunctionEvaluator<0, dim, Number>::value(*g,
                                                                       integrator.quadrature_point(q),
                                                                       this->time);
      }

      integrator.submit_value(cell_dirichlet_penalty * g_value, q);
    }

    integrator.integrate_scatter(dealii::EvaluationFlags::values, dst);
  }
}

template class CombinedOperator<2, float>;
template class CombinedOperator<2, double>;

template class CombinedOperator<3, float>;
template class CombinedOperator<3, double>;

} // namespace RANS
} // namespace ExaDG
