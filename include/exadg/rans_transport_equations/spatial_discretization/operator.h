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

#ifndef INCLUDE_EXADG_RANS_TRANSPORT_EQUATIONS_SPATIAL_DISCRETIZATION_OPERATOR_H_
#define INCLUDE_EXADG_RANS_TRANSPORT_EQUATIONS_SPATIAL_DISCRETIZATION_OPERATOR_H_

// ExaDG
#include <exadg/convection_diffusion/spatial_discretization/operator.h>
#include <exadg/rans_transport_equations/spatial_discretization/operators/combined_operator.h>

namespace ExaDG
{
namespace RANS
{
/*
 * Spatial discretization of the RANS transport equations (e.g. k and ln(omega) of a k-omega
 * model): the convection-diffusion operator of ConvDiff for each transport variable (one block of
 * the solution per variable), plus the RANS-specific parts (eddy viscosity, turbulence source
 * terms, cell Dirichlet condition, enrichment of RANS variables), which override the hooks of
 * ConvDiff::Operator.
 */

template<int dim, typename Number>
class Operator : public ConvDiff::Operator<dim, Number>
{
private:
  typedef ConvDiff::Operator<dim, Number> Base;

  typedef dealii::LinearAlgebra::distributed::Vector<Number> VectorType;

  typedef dealii::LinearAlgebra::distributed::BlockVector<Number> BlockVectorType;

public:
  Operator(std::shared_ptr<Grid<dim> const>                      grid,
           std::shared_ptr<dealii::Mapping<dim> const>           mapping,
           std::shared_ptr<MultigridMappings<dim, Number>> const multigrid_mappings,
           std::shared_ptr<ConvDiff::BoundaryDescriptor<dim> const> boundary_descriptor,
           std::shared_ptr<ConvDiff::FieldFunctions<dim> const>  field_functions,
           ConvDiff::Parameters const &                          param,
           std::string const &                                   field,
           MPI_Comm const &                                      mpi_comm);

  /*
   * Eddy viscosity: DG field of one component with the degree of the transport variables, nodal
   * values at the Gauss-Lobatto points (DoFHandler "eddy_viscosity" of the MatrixFree object).
   */
  void
  initialize_dof_vector_eddy_viscosity(VectorType & eddy_viscosity) const override;

  dealii::DoFHandler<dim> const &
  get_dof_handler_eddy_viscosity() const override;

  std::string
  get_dof_name_eddy_viscosity() const override;

  unsigned int
  get_dof_index_eddy_viscosity() const override;

  /*
   * Turbulence terms of the linear system of the BDF time step for Q^{n+1} (linearly implicit,
   * linearized at Q^n): dst += Explicit(Q^n) + Newton_Explicit(Q^n) + J(Q^n) Q^n.
   */
  void
  rhs_add_turbulence(BlockVectorType &       dst,
                     BlockVectorType const & solution_n,
                     double const            time_n,
                     double const            time,
                     VectorType const *      velocity) const override;

  // Newton solver: dst += terms treated Explicit at solution_n
  void
  evaluate_add_turbulence_explicit(BlockVectorType &       dst,
                                   BlockVectorType const & solution_n,
                                   double const            time_n,
                                   VectorType const *      velocity) const override;

  // Newton solver: dst += Newton_Explicit part of the terms treated Implicit at solution
  void
  evaluate_add_turbulence_newton_explicit(BlockVectorType &       dst,
                                          BlockVectorType const & solution,
                                          double const            time,
                                          VectorType const *      velocity) const override;

  // linear system: ConvDiff operator + Newton_Implicit part of the turbulence terms
  void
  vmult(BlockVectorType & dst, BlockVectorType const & src) const override;

  void
  update_eddy_viscosity(BlockVectorType const & src,
                        VectorType const *      velocity = nullptr) const override;

  void
  get_eddy_viscosity(VectorType & dst) const override;

  void
  get_turbulent_kinetic_energy(VectorType & dst, BlockVectorType const & solution) const override;

  // wall model: data of the fluid wall enrichment for the turbulence source terms
  void
  set_eddy_viscosity_wall_law(VectorType const & eddy_viscosity_wall_law) const override;

  void
  set_tke_production_from_wall_law(VectorType const & tke_production_from_wall_law,
                                   VectorType const & wall_cell_indicator) const override;

  void
  set_velocity_gradient_enriched(std::vector<VectorType> const & velocity_gradient,
                                 VectorType const &              indicator) const override;

  void
  set_function_enrichment_rans(
    std::shared_ptr<FunctionEnrichmentRANS<dim, Number>> function_enrichment_rans_in) override;

  void
  update_time_step_size(double const dt,
                        double const time,
                        double const end_time,
                        double const time_step_number) const override;

  void
  enforce_positivity(BlockVectorType & solution) const override;

  void
  rhs_add_cell_dirichlet(BlockVectorType & dst) const override;

#ifdef EXADG_DEBUG
  void
  apply_add_turbulence_jacobian_part(BlockVectorType &       dst,
                                     BlockVectorType const & src,
                                     unsigned int const      part) const override;

  void
  request_omega_balance(std::vector<double> const & x_stations,
                        unsigned int const          time_step) const override;
#endif

protected:
  // Gauss-Lobatto quadrature of the eddy viscosity (nodal collocation)
  std::string
  get_quad_name_eddy_velocity() const override;

  unsigned int
  get_quad_index_eddy_velocity() const override;

  // hooks of ConvDiff::Operator: eddy viscosity DoFHandler, mapping flags of the turbulence source
  // terms, Gauss-Lobatto quadrature
  void
  distribute_dofs_additional() override;

  void
  append_mapping_flags_additional(MatrixFreeData<dim, Number> & matrix_free_data) const override;

  void
  insert_dof_handlers_additional(MatrixFreeData<dim, Number> & matrix_free_data) const override;

  void
  insert_quadratures_additional(MatrixFreeData<dim, Number> & matrix_free_data) const override;

  // hooks of ConvDiff::Operator: turbulence model and turbulence source terms, turbulence block
  // Jacobi preconditioner, velocity of the turbulence model
  void
  setup_operators_additional() override;

  std::shared_ptr<PreconditionerBase<Number>>
  create_block_jacobi_preconditioner_additional(unsigned int const block) const override;

  void
  set_velocity_additional(VectorType const & velocity) override;

  std::shared_ptr<ConvDiff::CombinedOperator<dim, Number>>
  create_combined_operator() const override;

private:
  std::shared_ptr<CombinedOperator<dim, Number>>
  get_combined_operator(unsigned int const block) const;

  /*
   * Eddy viscosity field.
   */
  std::shared_ptr<dealii::FiniteElement<dim>> fe_eddy_viscosity;
  std::shared_ptr<dealii::DoFHandler<dim>>    dof_handler_eddy_viscosity;

  std::string const dof_index_eddy_viscosity = "eddy_viscosity";
  std::string const quad_index_eddy_velocity = "conv_diff_eddy_velocity";

  /*
   * Turbulence model (eddy viscosity from the RANS variables) and turbulence source terms.
   */
  std::shared_ptr<TurbulenceModel<dim, Number>> turbulence_model_ptr =
    std::make_shared<TurbulenceModel<dim, Number>>();

  std::shared_ptr<Operators::TurbulenceSourceKernel<dim, Number>> turbulence_source_kernel;
  TurbulenceSourceOperator<dim, Number>                           turbulence_source_operator;
};

} // namespace RANS
} // namespace ExaDG

#endif /* INCLUDE_EXADG_RANS_TRANSPORT_EQUATIONS_SPATIAL_DISCRETIZATION_OPERATOR_H_ */
