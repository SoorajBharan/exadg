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
#include <exadg/rans_transport_equations/spatial_discretization/operators/turbulence_source_operator.h>
#include <exadg/rans_transport_equations/spatial_discretization/turbulence_model.h>
#include <exadg/operators/wall_modelling/function_enrichment_rans.h>
#include <exadg/rans_transport_equations/spatial_discretization/operators/combined_operator.h>
#include <exadg/rans_transport_equations/user_interface/parameters.h>
#include <exadg/rans_transport_equations/user_interface/boundary_descriptor.h>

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

  typedef Operator<dim, Number> This;

  typedef dealii::VectorizedArray<Number> scalar;
  typedef dealii::Tensor<1, dim, scalar>  vector;

public:
  Operator(std::shared_ptr<Grid<dim> const>                      grid,
           std::shared_ptr<dealii::Mapping<dim> const>           mapping,
           std::shared_ptr<MultigridMappings<dim, Number>> const multigrid_mappings,
           std::shared_ptr<BoundaryDescriptor<dim> const> boundary_descriptor,
           std::shared_ptr<ConvDiff::FieldFunctions<dim> const>  field_functions,
           Parameters const &                          param,
           std::string const &                                   field,
           MPI_Comm const &                                      mpi_comm);

  TurbulenceModelData const &
  get_turbulence_model_data() const;

  /*
   * Eddy viscosity: DG field of one component with the degree of the transport variables, nodal
   * values at the Gauss-Lobatto points (DoFHandler "eddy_viscosity" of the MatrixFree object).
   */
  void
  initialize_dof_vector_eddy_viscosity(VectorType & eddy_viscosity) const;

  dealii::DoFHandler<dim> const &
  get_dof_handler_eddy_viscosity() const;

  std::string
  get_dof_name_eddy_viscosity() const;

  unsigned int
  get_dof_index_eddy_viscosity() const;

  /*
   * Turbulence terms of the linear system of the BDF time step for Q^{n+1} (linearly implicit,
   * linearized at Q^n): dst += Explicit(Q^n) + Newton_Explicit(Q^n) + J(Q^n) Q^n.
   */
  void
  rhs_add_turbulence(BlockVectorType &       dst,
                     BlockVectorType const & solution_n,
                     double const            time_n,
                     double const            time,
                     VectorType const *      velocity) const;

  // Newton solver: dst += terms treated Explicit at solution_n
  void
  evaluate_add_turbulence_explicit(BlockVectorType &       dst,
                                   BlockVectorType const & solution_n,
                                   double const            time_n,
                                   VectorType const *      velocity) const;

  // Newton solver: dst += Newton_Explicit part of the terms treated Implicit at solution
  void
  evaluate_add_turbulence_newton_explicit(BlockVectorType &       dst,
                                          BlockVectorType const & solution,
                                          double const            time,
                                          VectorType const *      velocity) const;

  // linear system: ConvDiff operator + Newton_Implicit part of the turbulence terms
  void
  vmult(BlockVectorType & dst, BlockVectorType const & src) const override;

  // mass operator; with enrichment of RANS variables the 2x2 block mass on the enriched cells
  void
  apply_mass_operator(BlockVectorType & dst, BlockVectorType const & src) const override;

  void
  apply_mass_operator_add(BlockVectorType & dst, BlockVectorType const & src) const override;

  // inverse mass operator; with enrichment of RANS variables the block inverse (thesis Eqs.
  // (6.16), (6.17)) on the enriched cells. dst and src may be the same vector.
  void
  apply_inverse_mass_operator(BlockVectorType & dst, BlockVectorType const & src) const override;

  // blocks of the RANS variables, plus one block W_tilde per enriched variable
  void
  initialize_dof_vector(BlockVectorType & src) const override;

  /*
   * Enrichment of RANS variables: re-expresses a stored solution W_bar + psi_old W_tilde in the
   * space with the current psi (L2 projection on the enriched cells, after
   * FunctionEnrichmentRANS::update()); identity on all other cells.
   */
  void
  project_enrichment_history(BlockVectorType & solution) const;

  /*
   * Enrichment of RANS variables, initial values: on the enriched cells the enriched variables
   * become the L2 projection of the wall law (u_tau of the fluid) onto the enriched space
   * (W_bar, W_tilde); all other cells and variables unchanged.
   */
  void
  initialize_enrichment(BlockVectorType & solution) const;

  /*
   * Enrichment of RANS variables: W_tilde blocks -> projector P onto the well-posed enrichment
   * modes (FunctionEnrichmentRANS); the linear systems are solved on W_tilde in range(P). No-op
   * without enrichment.
   */
  void
  apply_enrichment_projector(BlockVectorType & vector) const;

  // enrichment of RANS variables: k of the RANS solution (block 0) to FunctionEnrichmentRANS (k+
  // and wall distance of the wall cells, k criterion of the omega enrichment)
  void
  set_enrichment_turbulent_kinetic_energy(BlockVectorType const & solution) const;

  /*
   * Output (VTU, line plots): dst = src, with the enriched RANS block replaced by its total
   * field at the nodes, omega_bar + psi_omega omega_tilde (or W_bar + psi_omega W_tilde), on the
   * enriched cells. Without enrichment dst = src.
   */
  void
  get_solution_for_output(BlockVectorType & dst, BlockVectorType const & src) const override;

  void
  update_eddy_viscosity(BlockVectorType const & src,
                        VectorType const *      velocity = nullptr) const;

  void
  get_eddy_viscosity(VectorType & dst) const;

  void
  get_turbulent_kinetic_energy(VectorType & dst, BlockVectorType const & solution) const;

  // wall model: data of the fluid wall enrichment for the turbulence source terms
  void
  set_eddy_viscosity_wall_law(VectorType const & eddy_viscosity_wall_law) const;

  void
  set_tke_production_from_wall_law(VectorType const & tke_production_from_wall_law,
                                   VectorType const & wall_cell_indicator) const;

  void
  set_velocity_gradient_enriched(std::vector<VectorType> const & velocity_gradient,
                                 VectorType const &              indicator) const;

  void
  set_solution_previous_step(BlockVectorType const & solution_previous_step) const;

  void
  set_function_enrichment_rans(
    std::shared_ptr<FunctionEnrichmentRANS<dim, Number>> function_enrichment_rans_in);

  // nullptr: no enrichment of RANS variables
  std::shared_ptr<FunctionEnrichmentRANS<dim, Number>>
  get_function_enrichment_rans() const;

  void
  update_time_step_size(double const dt,
                        double const time,
                        double const end_time,
                        double const time_step_number) const override;

  void
  enforce_positivity(BlockVectorType & solution) const;

  void
  rhs_add_cell_dirichlet(BlockVectorType & dst) const;

#ifdef EXADG_DEBUG
  void
  apply_add_turbulence_jacobian_part(BlockVectorType &       dst,
                                     BlockVectorType const & src,
                                     unsigned int const      part) const;

  void
  request_omega_balance(std::vector<double> const & x_stations,
                        unsigned int const          time_step) const;

  // diagnostics of the wall layer of every enriched variable
  // (FunctionEnrichmentRANS::print_wall_diagnostics)
  void
  print_enrichment_wall_diagnostics(BlockVectorType const & solution,
                                    unsigned int const      time_step_number) const;
#endif

protected:
  // Gauss-Lobatto quadrature of the eddy viscosity (nodal collocation)
  std::string
  get_quad_name_eddy_velocity() const;

  unsigned int
  get_quad_index_eddy_velocity() const;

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
  create_combined_operator(unsigned int const block) const override;

  void
  evaluate_convective_term_additional(BlockVectorType &       dst,
                                      BlockVectorType const & src,
                                      double const            time) const override;

  // enrichment blocks: set to zero (rhs() overwrites dst; no boundary or source terms of their own)
  void
  rhs_additional(BlockVectorType & dst, double const time) const override;

  // enrichment of RANS variables: block mass on the enriched cells
  void
  apply_add_additional(BlockVectorType & dst, BlockVectorType const & src) const override;

private:
  std::shared_ptr<CombinedOperator<dim, Number>>
  get_combined_operator(unsigned int const block) const;

  /*
   * Enrichment of RANS variables, conv-diff operator: mass term of the enriched variables with
   * the block mass on the enriched cells, dst.block(r) += f (M_block - M) src (enriched cells),
   * dst.block(n_blocks + i) = f M_block src (psi v_tilde rows), f = scaling factor of the mass
   */
  void
  apply_add_enriched_mass_correction(BlockVectorType & dst, BlockVectorType const & src) const;

  /*
   * Enrichment of RANS variables, preconditioner of the W_tilde blocks: dst = (1/f) S^+ src, the
   * W_tilde part of the block inverse mass for a zero bar part (f = scaling factor of the mass)
   */
  void
  apply_enrichment_preconditioner(BlockVectorType & dst, BlockVectorType const & src) const;

  void
  cell_loop_convective_enriched(dealii::MatrixFree<dim, Number> const &       matrix_free,
                                std::vector<VectorType> &                     dst,
                                BlockVectorType const &                       src,
                                std::pair<unsigned int, unsigned int> const & cell_range) const;

  void
  face_loop_convective_enriched(dealii::MatrixFree<dim, Number> const &       matrix_free,
                                std::vector<VectorType> &                     dst,
                                BlockVectorType const &                       src,
                                std::pair<unsigned int, unsigned int> const & face_range) const;

  void
  boundary_face_loop_convective_enriched(
    dealii::MatrixFree<dim, Number> const &       matrix_free,
    std::vector<VectorType> &                     dst,
    BlockVectorType const &                       src,
    std::pair<unsigned int, unsigned int> const & face_range) const;

  // numerical flux of the convective term (DivergenceFormulation), as ExaDG's ConvectiveKernel
  scalar
  convective_flux_enriched(scalar const & value_m,
                           scalar const & value_p,
                           scalar const & normal_velocity_m,
                           scalar const & normal_velocity_p) const;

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
  mutable unsigned int variable_convective_enriched = 0;
  mutable double       time_convective_enriched     = 0.0;
  mutable std::vector<VectorType> enrichment_nodal;

  std::shared_ptr<FunctionEnrichmentRANS<dim, Number>> function_enrichment_rans;

  Parameters const & rans_param;

  // CellDirichlet functions of each transport variable (block); the ConvDiff part sees these
  // boundaries as Neumann with h = 0
  std::vector<std::map<dealii::types::boundary_id, std::shared_ptr<dealii::Function<dim>>>>
    cell_dirichlet_bc_block;
};

} // namespace RANS
} // namespace ExaDG

#endif /* INCLUDE_EXADG_RANS_TRANSPORT_EQUATIONS_SPATIAL_DISCRETIZATION_OPERATOR_H_ */
