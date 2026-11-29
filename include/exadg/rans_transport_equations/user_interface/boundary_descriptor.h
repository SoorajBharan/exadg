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

#ifndef INCLUDE_EXADG_RANS_TRANSPORT_EQUATIONS_USER_INTERFACE_BOUNDARY_DESCRIPTOR_H_
#define INCLUDE_EXADG_RANS_TRANSPORT_EQUATIONS_USER_INTERFACE_BOUNDARY_DESCRIPTOR_H_

// C/C++
#include <map>
#include <memory>
#include <vector>

// deal.II
#include <deal.II/base/function.h>
#include <deal.II/base/types.h>

// ExaDG
#include <exadg/convection_diffusion/user_interface/boundary_descriptor.h>
#include <exadg/convection_diffusion/user_interface/component_function.h>

namespace ExaDG
{
namespace RANS
{
// boundary type of one RANS variable (component) of a mixed boundary condition
enum class MixedBoundaryType
{
  Dirichlet,
  Neumann,
  CellDirichlet
};

template<int dim>
struct MixedBoundaryData
{
  std::vector<MixedBoundaryType>         component_bc_type;
  std::shared_ptr<dealii::Function<dim>> function;
};

/*
 * function in all components, except 0 in the components with zero_component[c] = true (used for
 * the CellDirichlet components of a mixed boundary: Neumann with h = 0 for the ConvDiff operator)
 */
template<int dim>
class FunctionWithZeroComponents : public dealii::Function<dim>
{
public:
  FunctionWithZeroComponents(std::shared_ptr<dealii::Function<dim>> function_in,
                             std::vector<bool> const &              zero_component_in)
    : dealii::Function<dim>(function_in->n_components, function_in->get_time()),
      function(function_in),
      zero_component(zero_component_in)
  {
    AssertThrow(zero_component.size() == function->n_components,
                dealii::ExcMessage("FunctionWithZeroComponents: one entry per component of the "
                                   "function (the function of a mixed boundary with a "
                                   "CellDirichlet component needs one component per variable)."));
  }

  void
  set_time(double const new_time) override
  {
    dealii::Function<dim>::set_time(new_time);
    function->set_time(new_time);
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const component = 0) const override
  {
    return zero_component[component] ? 0.0 : function->value(p, component);
  }

  dealii::Tensor<1, dim>
  gradient(dealii::Point<dim> const & p, unsigned int const component = 0) const override
  {
    return zero_component[component] ? dealii::Tensor<1, dim>() :
                                       function->gradient(p, component);
  }

private:
  std::shared_ptr<dealii::Function<dim>> function;

  std::vector<bool> const zero_component;
};

/*
 * Boundary conditions of the RANS transport equations: the ConvDiff conditions plus CellDirichlet
 * (u -> g in every cell with a face on the boundary, penalty lambda (u - g) v with
 * lambda = cell_dirichlet_penalty_factor / dt; the face itself is zero flux). Used for the
 * near-wall omega of the k-omega model (OpenFOAM omegaWallFunction, first cell).
 */
template<int dim>
struct BoundaryDescriptor
{
  std::map<dealii::types::boundary_id, std::shared_ptr<dealii::Function<dim>>> dirichlet_bc;

  std::map<dealii::types::boundary_id, std::shared_ptr<dealii::Function<dim>>> neumann_bc;

  std::map<dealii::types::boundary_id, MixedBoundaryData<dim>> mixed_bc;

  // CellDirichlet in all RANS variables
  std::map<dealii::types::boundary_id, std::shared_ptr<dealii::Function<dim>>> cell_dirichlet_bc;

  /*
   * Boundary conditions of the ConvDiff part of the RANS operator: CellDirichlet is a Neumann
   * boundary with h = 0 there (zero flux face); the cell values are imposed by RANS::CombinedOperator.
   */
  std::shared_ptr<ConvDiff::BoundaryDescriptor<dim>>
  get_conv_diff_boundary_descriptor() const
  {
    std::shared_ptr<ConvDiff::BoundaryDescriptor<dim>> conv_diff =
      std::make_shared<ConvDiff::BoundaryDescriptor<dim>>();

    conv_diff->dirichlet_bc = dirichlet_bc;
    conv_diff->neumann_bc   = neumann_bc;

    for(auto const & [boundary_id, function] : cell_dirichlet_bc)
      conv_diff->neumann_bc.insert(
        {boundary_id, std::make_shared<dealii::Functions::ZeroFunction<dim>>(function->n_components)});

    for(auto const & [boundary_id, mixed_data] : mixed_bc)
    {
      ConvDiff::MixedBoundaryData<dim> conv_diff_data;
      std::vector<bool>                zero_component(mixed_data.component_bc_type.size(), false);
      bool                             has_cell_dirichlet = false;

      for(unsigned int c = 0; c < mixed_data.component_bc_type.size(); ++c)
      {
        MixedBoundaryType const type = mixed_data.component_bc_type[c];
        conv_diff_data.component_bc_type.push_back(type == MixedBoundaryType::Dirichlet ?
                                                     ConvDiff::BoundaryType::Dirichlet :
                                                     ConvDiff::BoundaryType::Neumann);
        if(type == MixedBoundaryType::CellDirichlet)
        {
          zero_component[c]  = true;
          has_cell_dirichlet = true;
        }
      }

      // without CellDirichlet component: the function of the application unchanged
      conv_diff_data.function =
        has_cell_dirichlet ?
          std::make_shared<FunctionWithZeroComponents<dim>>(mixed_data.function, zero_component) :
          mixed_data.function;

      conv_diff->mixed_bc.insert({boundary_id, conv_diff_data});
    }

    return conv_diff;
  }

  // CellDirichlet functions of RANS variable (component); empty: no CellDirichlet boundary
  std::map<dealii::types::boundary_id, std::shared_ptr<dealii::Function<dim>>>
  get_cell_dirichlet_bc_of_component(unsigned int const component) const
  {
    std::map<dealii::types::boundary_id, std::shared_ptr<dealii::Function<dim>>> cell_dirichlet;

    for(auto const & [boundary_id, function] : cell_dirichlet_bc)
      cell_dirichlet.insert({boundary_id, ConvDiff::get_component_function(function, component)});

    for(auto const & [boundary_id, mixed_data] : mixed_bc)
    {
      AssertThrow(component < mixed_data.component_bc_type.size(),
                  dealii::ExcMessage("Mixed boundary condition: no boundary type specified for "
                                     "component " +
                                     std::to_string(component) + "."));

      if(mixed_data.component_bc_type[component] == MixedBoundaryType::CellDirichlet)
        cell_dirichlet.insert(
          {boundary_id, ConvDiff::get_component_function(mixed_data.function, component)});
    }

    return cell_dirichlet;
  }
};

} // namespace RANS
} // namespace ExaDG

#endif /* INCLUDE_EXADG_RANS_TRANSPORT_EQUATIONS_USER_INTERFACE_BOUNDARY_DESCRIPTOR_H_ */
