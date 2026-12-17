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

//deal.II
#include <deal.II/base/quadrature_lib.h>
#include <exadg/operators/finite_element.h>
#include <exadg/rans_transport_equations/preconditioners/turbulence_block_jacobi_preconditioner.h>
#include <exadg/utilities/section_profile.h>

// ExaDG
#include <exadg/rans_transport_equations/spatial_discretization/operator.h>
#include <exadg/functions_and_boundary_conditions/evaluate_functions.h>

namespace ExaDG
{
namespace RANS
{
template<int dim, typename Number>
Operator<dim, Number>::Operator(
  std::shared_ptr<Grid<dim> const>                         grid,
  std::shared_ptr<dealii::Mapping<dim> const>              mapping,
  std::shared_ptr<MultigridMappings<dim, Number>> const    multigrid_mappings,
  std::shared_ptr<BoundaryDescriptor<dim> const> boundary_descriptor,
  std::shared_ptr<ConvDiff::FieldFunctions<dim> const>     field_functions,
  Parameters const &                                       param,
  std::string const &                                      field,
  MPI_Comm const &                                         mpi_comm)
  : Base(grid,
         mapping,
         multigrid_mappings,
         boundary_descriptor->get_conv_diff_boundary_descriptor(),
         field_functions,
         param,
         field,
         mpi_comm),
    rans_param(param)
{
  // CellDirichlet functions of each transport variable
  cell_dirichlet_bc_block.resize(this->n_blocks);
  for(unsigned int b = 0; b < this->n_blocks; ++b)
    cell_dirichlet_bc_block[b] = boundary_descriptor->get_cell_dirichlet_bc_of_component(b);
  // eddy viscosity: one component, same polynomial degree as the transport variables
  fe_eddy_viscosity =
    create_finite_element<dim>(ElementType::Hypercube, true, 1, rans_param.degree);
  dof_handler_eddy_viscosity =
    std::make_shared<dealii::DoFHandler<dim>>(*this->grid->triangulation);

  dealii::QGaussLobatto<dim> const check_quad(rans_param.degree + 1);
  auto const &                     support_points = fe_eddy_viscosity->get_unit_support_points();
  AssertDimension(support_points.size(), check_quad.size());
  for(unsigned int i = 0; i < support_points.size(); ++i)
    AssertThrow(support_points[i].distance(check_quad.point(i)) < 1e-12,
                dealii::ExcMessage(
                  "fe_eddy_viscosity's unit support points do not coincide with quad_index_eddy_velocity (QGaussLobatto). The nodal collocation in TurbulenceModel::cell_loop() is invalid for this deal.II version/FE choice -- build quad_index_eddy_velocity from fe_eddy_viscosity->get_unit_support_points() directly instead."));

  // the constructor of ConvDiff::Operator distributed its DoFs before this object existed (a
  // virtual call there runs the ConvDiff version of the hook): distribute the eddy viscosity here
  distribute_dofs_additional();
}

template<int dim, typename Number>
TurbulenceModelData const &
Operator<dim, Number>::get_turbulence_model_data() const
{
  return rans_param.turbulence_model_data;
}

template<int dim, typename Number>
void
Operator<dim, Number>::initialize_dof_vector_eddy_viscosity(VectorType & eddy_viscosity) const
{
  this->matrix_free->initialize_dof_vector(eddy_viscosity, get_dof_index_eddy_viscosity());
}

template<int dim, typename Number>
dealii::DoFHandler<dim> const &
Operator<dim, Number>::get_dof_handler_eddy_viscosity() const
{
  return this->matrix_free_data->get_dof_handler(get_dof_name_eddy_viscosity());
}

template<int dim, typename Number>
std::string
Operator<dim, Number>::get_dof_name_eddy_viscosity() const
{
  return dof_index_eddy_viscosity;
}

template<int dim, typename Number>
unsigned int
Operator<dim, Number>::get_dof_index_eddy_viscosity() const
{
  return this->matrix_free_data->get_dof_index(get_dof_name_eddy_viscosity());
}

template<int dim, typename Number>
std::string
Operator<dim, Number>::get_quad_name_eddy_velocity() const
{
  return this->field + quad_index_eddy_velocity;
}

template<int dim, typename Number>
unsigned int
Operator<dim, Number>::get_quad_index_eddy_velocity() const
{
  return this->matrix_free_data->get_quad_index(this->field + quad_index_eddy_velocity);
}

template<int dim, typename Number>
void
Operator<dim, Number>::distribute_dofs_additional()
{
  dof_handler_eddy_viscosity->distribute_dofs(*fe_eddy_viscosity);
}

template<int dim, typename Number>
void
Operator<dim, Number>::append_mapping_flags_additional(
  MatrixFreeData<dim, Number> & matrix_free_data) const
{
  matrix_free_data.append_mapping_flags(
    Operators::TurbulenceSourceKernel<dim, Number>::get_mapping_flags());
}

template<int dim, typename Number>
void
Operator<dim, Number>::insert_dof_handlers_additional(
  MatrixFreeData<dim, Number> & matrix_free_data) const
{
  matrix_free_data.insert_dof_handler(&(*dof_handler_eddy_viscosity), get_dof_name_eddy_viscosity());
  matrix_free_data.insert_constraint(&this->affine_constraints, get_dof_name_eddy_viscosity());
}

template<int dim, typename Number>
void
Operator<dim, Number>::insert_quadratures_additional(
  MatrixFreeData<dim, Number> & matrix_free_data) const
{
  std::shared_ptr<dealii::Quadrature<dim>> quadrature_eddy_velocity =
    std::make_shared<dealii::QGaussLobatto<dim>>(rans_param.degree + 1);
  matrix_free_data.insert_quadrature(*quadrature_eddy_velocity, get_quad_name_eddy_velocity());
}

template<int dim, typename Number>
void
Operator<dim, Number>::setup_operators_additional()
{
  AssertThrow(not rans_param.use_overintegration,
              dealii::ExcMessage("Overintegration is not implemented in combination with the turbulence source terms."));

  AssertThrow(rans_param.problem_type == ConvDiff::ProblemType::Unsteady and
                rans_param.temporal_discretization == ConvDiff::TemporalDiscretization::BDF,
              dealii::ExcMessage("Turbulence model: only unsteady problems with BDF time integration are implemented (no explicit Runge-Kutta, no steady solver)."));

  // CellDirichlet: the penalty is part of the BDF combined operator only (stiff, lambda ~ 1/dt);
  // multigrid level operators do not get lambda
  bool has_cell_dirichlet = false;
  for(unsigned int b = 0; b < this->n_blocks; ++b)
    has_cell_dirichlet = has_cell_dirichlet or not cell_dirichlet_bc_block[b].empty();
  if(has_cell_dirichlet)
  {
    AssertThrow(rans_param.problem_type == ConvDiff::ProblemType::Unsteady and
                  rans_param.temporal_discretization == ConvDiff::TemporalDiscretization::BDF,
                dealii::ExcMessage("CellDirichlet boundary: only unsteady problems with BDF time integration are implemented."));
    AssertThrow(rans_param.preconditioner != ConvDiff::Preconditioner::Multigrid,
                dealii::ExcMessage("CellDirichlet boundary: multigrid preconditioner not implemented (use BlockJacobi)."));
  }

  // turbulence model (eddy viscosity)
  turbulence_model_ptr->diffusivity = rans_param.diffusivity;

  turbulence_model_ptr->initialize(*this->matrix_free,
                                   rans_param.turbulence_model_data,
                                   this->get_dof_index(),
                                   get_dof_index_eddy_viscosity(),
                                   this->get_dof_index_velocity(),
                                   this->get_quad_index(),
                                   get_quad_index_eddy_velocity());

  // sigma_i of the turbulent diffusion, from the RANS model (Wilcox 1988: sigma* for k, sigma for
  // omega)
  auto const & rans_model = turbulence_model_ptr->get_eddy_viscosity_evaluator().get_model();

  AssertThrow(rans_model.get_n_variables() == this->n_blocks,
              dealii::ExcMessage("Number of transport variables and of RANS model variables "
                                 "do not match."));

  std::vector<double> eddy_viscosity_factor(this->n_blocks, 0.0);
  for(unsigned int b = 0; b < this->n_blocks; ++b)
    eddy_viscosity_factor[b] = rans_model.get_diffusion_factor(b);

  // turbulence source terms
  TurbulenceSourceOperatorData<dim> turbulence_source_operator_data;
  turbulence_source_operator_data.dof_index  = this->get_dof_index();
  turbulence_source_operator_data.quad_index = this->get_quad_index();

  Operators::TurbulenceSourceKernelData<dim> turbulence_source_kernel_data;
  turbulence_source_kernel_data.dof_index                = this->get_dof_index();
  turbulence_source_kernel_data.dof_index_velocity       = this->get_dof_index_velocity();
  turbulence_source_kernel_data.dof_index_eddy_viscosity = get_dof_index_eddy_viscosity();
  turbulence_source_kernel_data.turbulence_model_data    = rans_param.turbulence_model_data;
  turbulence_source_kernel_data.diffusivity              = rans_param.diffusivity;
  turbulence_source_kernel_data.k_log =
    rans_param.turbulence_model_data.positivity_preserving_limiter[0] ==
    PositivityPreservingLimiter::LogarithmicTransportVariable;
  turbulence_source_kernel_data.omega_log =
    rans_param.turbulence_model_data.positivity_preserving_limiter[1] ==
    PositivityPreservingLimiter::LogarithmicTransportVariable;

  turbulence_source_kernel_data.production_implicit =
    rans_param.treatment_of_production == TreatmentOfProduction::Implicit;
  turbulence_source_kernel_data.dissipation_implicit =
    rans_param.treatment_of_dissipation == TreatmentOfDissipation::Implicit;
  turbulence_source_kernel_data.square_gradient_implicit =
    rans_param.treatment_of_square_gradient == TreatmentOfSquareGradient::Implicit;
  turbulence_source_kernel_data.cross_diffusion_implicit =
    turbulence_model_ptr->get_eddy_viscosity_evaluator().get_model().has_cross_diffusion() and
    rans_param.treatment_of_cross_diffusion == TreatmentOfCrossDiffusion::Implicit;
  turbulence_source_kernel_data.viscosity_implicit =
    rans_param.treatment_of_variable_viscosity == TreatmentOfVariableViscosity::Implicit;

  turbulence_source_kernel_data.eddy_viscosity_factor = eddy_viscosity_factor;
  turbulence_source_kernel_data.IP_factor             = rans_param.IP_factor;

  turbulence_source_kernel_data.bc = this->boundary_descriptor_block;

  turbulence_source_kernel = std::make_shared<Operators::TurbulenceSourceKernel<dim, Number>>();
  turbulence_source_kernel->turbulence_model_ptr = turbulence_model_ptr;
  turbulence_source_kernel->reinit(*this->matrix_free,
                                   turbulence_source_kernel_data,
                                   this->get_quad_index());

  if(rans_param.use_analytical_velocity or rans_param.use_analytical_velocity_gradient)
  {
    AssertThrow(this->field_functions->velocity != nullptr,
                dealii::ExcMessage("use_analytical_velocity: set field_functions->velocity."));
    turbulence_source_kernel->set_analytical_velocity(this->field_functions->velocity);
  }

  turbulence_source_operator.initialize(*this->matrix_free,
                                        turbulence_source_operator_data,
                                        turbulence_source_kernel);
}

template<int dim, typename Number>
std::shared_ptr<PreconditionerBase<Number>>
Operator<dim, Number>::create_block_jacobi_preconditioner_additional(unsigned int const block) const
{
  // matrix-free block Jacobi that includes the turbulence Newton_Implicit terms (no matrices)
  bool const use_turbulence_block_jacobi =
    rans_param.implement_block_diagonal_preconditioner_matrix_free and
    turbulence_source_operator.has_implicit_terms();

  if(not use_turbulence_block_jacobi)
    return nullptr;

  Elementwise::IterativeSolverData solver_data;
  solver_data.solver_type = rans_param.solver_block_diagonal;
  solver_data.solver_data = rans_param.solver_data_block_diagonal;

  return std::make_shared<TurbulenceBlockJacobiPreconditioner<dim, Number>>(
    *this->combined_operator[block],
    turbulence_source_operator,
    block,
    rans_param.preconditioner_block_diagonal,
    solver_data);
}

template<int dim, typename Number>
void
Operator<dim, Number>::set_velocity_additional(VectorType const & velocity)
{
  turbulence_model_ptr->set_velocity_ptr(velocity);
}

template<int dim, typename Number>
void
Operator<dim, Number>::rhs_add_turbulence(BlockVectorType &       dst,
                                          BlockVectorType const & solution_n,
                                          double const            time_n,
                                          double const            time,
                                          VectorType const *      velocity) const
{
  AssertThrow(velocity != nullptr and velocity->size() > 0,
              dealii::ExcMessage("Turbulence model: the velocity field is not initialized."));

  turbulence_source_operator.set_velocity_ptr(*velocity);

  // terms treated Explicit, at the previous time step Q^n
  turbulence_source_operator.evaluate_add_explicit(dst, solution_n, time_n);

  // terms treated Implicit, linearized at Q^n: Newton_Explicit + J(Q^n) Q^n, since the unknown of
  // the linear system is Q^{n+1} = Q^n + dQ (J(Q^n) Q^{n+1} is applied in vmult())
  turbulence_source_operator.evaluate_add_newton_explicit(dst, solution_n, time);
  turbulence_source_operator.apply_add_newton_implicit(dst, solution_n);
}

template<int dim, typename Number>
void
Operator<dim, Number>::evaluate_add_turbulence_explicit(BlockVectorType &       dst,
                                                        BlockVectorType const & solution_n,
                                                        double const            time_n,
                                                        VectorType const *      velocity) const
{
  AssertThrow(velocity != nullptr, dealii::ExcMessage("velocity pointer is not initialized."));

  turbulence_source_operator.set_velocity_ptr(*velocity);
  turbulence_source_operator.evaluate_add_explicit(dst, solution_n, time_n);
}

template<int dim, typename Number>
void
Operator<dim, Number>::evaluate_add_turbulence_newton_explicit(BlockVectorType &       dst,
                                                               BlockVectorType const & solution,
                                                               double const            time,
                                                               VectorType const * velocity) const
{
  AssertThrow(velocity != nullptr, dealii::ExcMessage("velocity pointer is not initialized."));

  turbulence_source_operator.set_velocity_ptr(*velocity);
  turbulence_source_operator.evaluate_add_newton_explicit(dst, solution, time);
}

template<int dim, typename Number>
void
Operator<dim, Number>::vmult(BlockVectorType & dst, BlockVectorType const & src) const
{
#ifdef EXADG_PROFILE
  auto t_prof = SectionProfile::Clock::now();
#endif

  // enrichment of RANS variables: operator restricted to W_tilde in range(P), P J P
  BlockVectorType const * src_operator = &src;
  BlockVectorType         src_projected;
  if(this->function_enrichment_rans)
  {
    src_projected = src;
    this->apply_enrichment_projector(src_projected);
    src_operator = &src_projected;
  }

  // block-diagonal part: operator of each transport variable acting on its own block
  this->vmult_transport_variables(dst, *src_operator);

  // enrichment of RANS variables: block mass on the enriched cells
  this->apply_add_enriched_mass_correction(dst, *src_operator);

#ifdef EXADG_PROFILE
  SectionProfile::lap("scal 3b vmult: conv-diff operator", t_prof);
#endif

  // Newton_Implicit part of the turbulence terms treated Implicit
  turbulence_source_operator.apply_add_newton_implicit(dst, *src_operator);

  // enrichment of RANS variables: W_tilde rows in range(P)
  this->apply_enrichment_projector(dst);

#ifdef EXADG_PROFILE
  SectionProfile::lap("scal 3c vmult: turbulence Jacobian", t_prof);
#endif
}

template<int dim, typename Number>
void
Operator<dim, Number>::update_eddy_viscosity(BlockVectorType const & src,
                                             VectorType const *      velocity) const
{
  AssertThrow(rans_param.diffusive_problem(),
              dealii::ExcMessage("Updating viscosity reasonable for diffusive problem"));

  if(velocity != nullptr)
  {
    turbulence_model_ptr->set_velocity_ptr(*velocity);
  }

  // enrichment of RANS variables: W_node = W_bar_node + (psi W_tilde)_node on enriched cells
  if(this->function_enrichment_rans)
  {
    unsigned int const n_enriched = this->function_enrichment_rans->n_variables();
    this->enrichment_nodal.resize(n_enriched);
    for(unsigned int i = 0; i < n_enriched; ++i)
    {
      this->matrix_free->initialize_dof_vector(this->enrichment_nodal[i], this->get_dof_index());
      this->function_enrichment_rans->compute_enrichment_nodal(i,
                                                               this->enrichment_nodal[i],
                                                               src.block(this->n_blocks + i));
      turbulence_model_ptr->set_enrichment_nodal(
        this->function_enrichment_rans->get_rans_index(i), &this->enrichment_nodal[i]);
    }
  }

  turbulence_model_ptr->set_viscosity(src);
}

template<int dim, typename Number>
void
Operator<dim, Number>::get_eddy_viscosity(VectorType & dst) const
{
  turbulence_model_ptr->get_eddy_viscosity(dst);
}

template<int dim, typename Number>
void
Operator<dim, Number>::get_turbulent_kinetic_energy(VectorType &            dst,
                                                    BlockVectorType const & solution) const
{
  turbulence_model_ptr->get_turbulent_kinetic_energy(dst, solution);
}

template<int dim, typename Number>
void
Operator<dim, Number>::set_eddy_viscosity_wall_law(VectorType const & eddy_viscosity_wall_law) const
{
  AssertThrow(turbulence_source_kernel != nullptr,
              dealii::ExcMessage("set_eddy_viscosity_wall_law: no turbulence source terms."));
  turbulence_source_kernel->set_eddy_viscosity_wall_law_ptr(eddy_viscosity_wall_law);
}

template<int dim, typename Number>
void
Operator<dim, Number>::set_solution_previous_step(BlockVectorType const & solution_previous_step) const
{
  AssertThrow(turbulence_source_kernel != nullptr,
              dealii::ExcMessage("set_solution_previous_step: no turbulence source terms."));
  turbulence_source_kernel->set_solution_previous_step_ptr(solution_previous_step);
}

template<int dim, typename Number>
void
Operator<dim, Number>::set_tke_production_from_wall_law(
  VectorType const & tke_production_from_wall_law,
  VectorType const & wall_cell_indicator) const
{
  AssertThrow(turbulence_source_kernel != nullptr,
              dealii::ExcMessage("set_tke_production_from_wall_law: no turbulence source terms."));
  turbulence_source_kernel->set_tke_production_from_wall_law_ptr(tke_production_from_wall_law,
                                                                 wall_cell_indicator);
}

template<int dim, typename Number>
void
Operator<dim, Number>::set_velocity_gradient_enriched(
  std::vector<VectorType> const & velocity_gradient,
  VectorType const &              indicator) const
{
  AssertThrow(turbulence_source_kernel != nullptr,
              dealii::ExcMessage("set_velocity_gradient_enriched: no turbulence source terms."));
  turbulence_source_kernel->set_velocity_gradient_enriched_ptr(velocity_gradient, indicator);
}

template<int dim, typename Number>
void
Operator<dim, Number>::set_function_enrichment_rans(
  std::shared_ptr<FunctionEnrichmentRANS<dim, Number>> function_enrichment_rans_in)
{
  this->function_enrichment_rans = function_enrichment_rans_in;

  // source terms of the enriched wall cells
  turbulence_source_operator.set_function_enrichment_rans(this->function_enrichment_rans);

  if(this->function_enrichment_rans)
  {
    // the molecular diffusion of the enriched cells is part of the turbulence terms; with an
    // explicit turbulent viscosity it would become explicit at the wall (stiff)
    AssertThrow(rans_param.treatment_of_variable_viscosity ==
                  TreatmentOfVariableViscosity::Implicit,
                dealii::ExcMessage("Enrichment of RANS variables requires "
                                   "TreatmentOfVariableViscosity::Implicit."));

    // molecular diffusion of the enriched variables switched off on the enriched cells
    if(rans_param.diffusive_problem() and not this->combined_operator.empty())
      for(unsigned int i = 0; i < this->function_enrichment_rans->n_variables(); ++i)
      {
        auto const fer = this->function_enrichment_rans;
        get_combined_operator(fer->get_rans_index(i))->set_cells_without_diffusion([fer](dealii::types::global_cell_index const index) { return fer->is_enriched_cell(index); });
      }

    // preconditioner of the W_tilde blocks
    this->block_preconditioner.set_additional_blocks_preconditioner(
      [this](BlockVectorType & dst, BlockVectorType const & src) {
        this->apply_enrichment_preconditioner(dst, src);
      });
  }
}

template<int dim, typename Number>
std::shared_ptr<FunctionEnrichmentRANS<dim, Number>>
Operator<dim, Number>::get_function_enrichment_rans() const
{
  return function_enrichment_rans;
}

template<int dim, typename Number>
void
Operator<dim, Number>::update_time_step_size(double const dt,
                                             double const time,
                                             double const end_time,
                                             double const time_step_number) const
{
  turbulence_source_operator.set_time_step_size(dt, time, end_time, time_step_number);

  // CellDirichlet: lambda = cell_dirichlet_penalty_factor / dt, the same in rhs_add_cell_dirichlet()
  // (called after this function) and in the residual / linear system of this time step
  for(unsigned int b = 0; b < this->combined_operator.size(); ++b)
    get_combined_operator(b)->set_cell_dirichlet_penalty(rans_param.cell_dirichlet_penalty_factor / dt);

}

template<int dim, typename Number>
void
Operator<dim, Number>::rhs_add_cell_dirichlet(BlockVectorType & dst) const
{
  // time of the combined operators: set by rhs() just before
  for(unsigned int b = 0; b < this->combined_operator.size(); ++b)
    get_combined_operator(b)->rhs_add_cell_dirichlet(dst.block(b));
}

template<int dim, typename Number>
std::shared_ptr<ConvDiff::CombinedOperator<dim, Number>>
Operator<dim, Number>::create_combined_operator(unsigned int const block) const
{
  std::shared_ptr<CombinedOperator<dim, Number>> combined_operator_rans =
    std::make_shared<CombinedOperator<dim, Number>>();

  // CellDirichlet boundaries of this transport variable, read in initialize()
  combined_operator_rans->set_cell_dirichlet_boundaries(cell_dirichlet_bc_block[block]);

  return combined_operator_rans;
}

template<int dim, typename Number>
std::shared_ptr<CombinedOperator<dim, Number>>
Operator<dim, Number>::get_combined_operator(unsigned int const block) const
{
  std::shared_ptr<CombinedOperator<dim, Number>> const combined_operator_rans =
    std::dynamic_pointer_cast<CombinedOperator<dim, Number>>(this->combined_operator[block]);

  AssertThrow(combined_operator_rans != nullptr,
              dealii::ExcMessage("RANS::Operator: combined operator is not a RANS::CombinedOperator."));

  return combined_operator_rans;
}

template<int dim, typename Number>
void
Operator<dim, Number>::enforce_positivity(BlockVectorType & solution) const
{
  turbulence_model_ptr->enforce_positivity(solution);
}

template<int dim, typename Number>
void
Operator<dim, Number>::evaluate_convective_term_additional(BlockVectorType &       dst,
                                                           BlockVectorType const & src,
                                                           double const            time) const
{
  if(not this->function_enrichment_rans)
    return;

  AssertThrow(rans_param.formulation_convective_term ==
                ConvDiff::FormulationConvectiveTerm::DivergenceFormulation,
              dealii::ExcMessage("Enrichment of RANS variables: only the DivergenceFormulation of the convective term is implemented."));

  FunctionEnrichmentRANS<dim, Number> const & fer   = *this->function_enrichment_rans;
  dealii::MatrixFree<dim, Number> const &     mf_en = *fer.get_matrix_free();

  time_convective_enriched = time;

  for(unsigned int i = 0; i < fer.n_variables(); ++i)
  {
    unsigned int const r = fer.get_rans_index(i);
    unsigned int const e = this->n_blocks + i;

    variable_convective_enriched = i;

    // input: W_bar (shadow layout, enriched + halo cells), W_tilde
    BlockVectorType src_enriched(2);
    mf_en.initialize_dof_vector(src_enriched.block(0), fer.get_dof_index_dg());
    mf_en.initialize_dof_vector(src_enriched.block(1), fer.get_dof_index_en());
    fer.copy_global_to_wall_layout(src.block(r), src_enriched.block(0));
    src_enriched.block(1).copy_locally_owned_data_from(src.block(e));
    src_enriched.collect_sizes();

    // output: v_bar rows (shadow layout), psi v_tilde rows
    std::vector<VectorType> dst_enriched(2);
    mf_en.initialize_dof_vector(dst_enriched[0], fer.get_dof_index_dg());
    mf_en.initialize_dof_vector(dst_enriched[1], fer.get_dof_index_en());

    mf_en.loop(&This::cell_loop_convective_enriched,
               &This::face_loop_convective_enriched,
               &This::boundary_face_loop_convective_enriched,
               this,
               dst_enriched,
               src_enriched,
               true /*zero_dst*/);

    fer.add_wall_layout_to_global(dst_enriched[0], dst.block(r));
    dst.block(e) = dst_enriched[1];
  }
}

template<int dim, typename Number>
void
Operator<dim, Number>::cell_loop_convective_enriched(
  dealii::MatrixFree<dim, Number> const &       matrix_free_en,
  std::vector<VectorType> &                     dst,
  BlockVectorType const &                       src,
  std::pair<unsigned int, unsigned int> const & cell_range) const
{
  typedef dealii::FEEvaluation<dim, -1, 0, 1, Number> CellIntegratorScalar;

  FunctionEnrichmentRANS<dim, Number> const & fer = *this->function_enrichment_rans;

  // only enriched cells (hp: one active_fe_index per range)
  if(matrix_free_en.get_cell_range_category(cell_range) != fer.get_active_fe_index())
    return;

  unsigned int const i = variable_convective_enriched;

  CellIntegratorScalar phi_bar(
    matrix_free_en, fer.get_dof_index_dg(), fer.get_quad_index(), 0, fer.get_active_fe_index());
  CellIntegratorScalar phi_tilde(
    matrix_free_en, fer.get_dof_index_en(), fer.get_quad_index(), 0, fer.get_active_fe_index());

  for(unsigned int cell = cell_range.first; cell < cell_range.second; ++cell)
  {
    phi_bar.reinit(cell);
    phi_tilde.reinit(cell);
    phi_bar.gather_evaluate(src.block(0), dealii::EvaluationFlags::values);
    phi_tilde.gather_evaluate(src.block(1), dealii::EvaluationFlags::values);

    for(unsigned int q = 0; q < phi_bar.n_q_points; ++q)
    {
      scalar const psi        = fer.get_psi_cell(i, cell, q);
      vector const grad_psi   = fer.get_grad_psi_cell(i, cell, q);
      vector const velocity   = fer.get_velocity_value_cell(cell, q);
      scalar const enrichment = psi * phi_tilde.get_value(q); // psi W_tilde
      scalar const total      = phi_bar.get_value(q) + enrichment;

      // v_bar rows: -(psi W_tilde) u . grad v_bar
      phi_bar.submit_gradient(-enrichment * velocity, q);

      // psi v_tilde rows: -W_h u . grad(psi v_tilde) = -W_h u . (psi grad v_tilde + v_tilde grad psi)
      vector const flux = -total * velocity;
      phi_tilde.submit_gradient(psi * flux, q);
      phi_tilde.submit_value(flux * grad_psi, q);
    }

    phi_bar.integrate_scatter(dealii::EvaluationFlags::gradients, dst[0]);
    phi_tilde.integrate_scatter(dealii::EvaluationFlags::values | dealii::EvaluationFlags::gradients,
                                dst[1]);
  }
}

template<int dim, typename Number>
typename Operator<dim, Number>::scalar
Operator<dim, Number>::convective_flux_enriched(scalar const & value_m,
                                                scalar const & value_p,
                                                scalar const & normal_velocity_m,
                                                scalar const & normal_velocity_p) const
{
  scalar flux = 0.5 * (normal_velocity_m * value_m + normal_velocity_p * value_p);

  if(rans_param.numerical_flux_convective_operator ==
     ConvDiff::NumericalFluxConvectiveOperator::LaxFriedrichsFlux)
    flux += 0.5 * std::max(std::abs(normal_velocity_m), std::abs(normal_velocity_p)) *
            (value_m - value_p);

  return flux;
}

template<int dim, typename Number>
void
Operator<dim, Number>::face_loop_convective_enriched(
  dealii::MatrixFree<dim, Number> const &       matrix_free_en,
  std::vector<VectorType> &                     dst,
  BlockVectorType const &                       src,
  std::pair<unsigned int, unsigned int> const & face_range) const
{
  typedef dealii::FEFaceEvaluation<dim, -1, 0, 1, Number> FaceIntegratorScalar;

  FunctionEnrichmentRANS<dim, Number> const & fer = *this->function_enrichment_rans;

  unsigned int const enriched_fe_index = fer.get_active_fe_index();
  std::array<unsigned int, 2> const fe_index = {
    {matrix_free_en.get_face_active_fe_index(face_range, true),
     matrix_free_en.get_face_active_fe_index(face_range, false)}};

  // faces with an enriched cell on one side (the other side: enriched or halo)
  if(fe_index[0] != enriched_fe_index and fe_index[1] != enriched_fe_index)
    return;

  unsigned int const i = variable_convective_enriched;

  std::array<std::shared_ptr<FaceIntegratorScalar>, 2> phi_bar, phi_tilde;
  for(unsigned int side = 0; side < 2; ++side)
  {
    bool const interior = (side == 0);
    phi_bar[side]       = std::make_shared<FaceIntegratorScalar>(
      matrix_free_en, interior, fer.get_dof_index_dg(), fer.get_quad_index(), 0, fe_index[side]);
    if(fe_index[side] == enriched_fe_index)
      phi_tilde[side] = std::make_shared<FaceIntegratorScalar>(
        matrix_free_en, interior, fer.get_dof_index_en(), fer.get_quad_index(), 0, fe_index[side]);
  }

  for(unsigned int face = face_range.first; face < face_range.second; ++face)
  {
    for(unsigned int side = 0; side < 2; ++side)
    {
      phi_bar[side]->reinit(face);
      phi_bar[side]->gather_evaluate(src.block(0), dealii::EvaluationFlags::values);
      if(phi_tilde[side])
      {
        phi_tilde[side]->reinit(face);
        phi_tilde[side]->gather_evaluate(src.block(1), dealii::EvaluationFlags::values);
      }
    }

    for(unsigned int q = 0; q < phi_bar[0]->n_q_points; ++q)
    {
      vector const normal = phi_bar[0]->get_normal_vector(q);

      // enrichment part psi W_tilde (0 on a halo side), total W_h, normal velocity on both sides
      std::array<scalar, 2> psi, enrichment, total, normal_velocity;
      for(unsigned int side = 0; side < 2; ++side)
      {
        psi[side] = phi_tilde[side] ? fer.get_psi_face(i, face, side == 0, q) :
                                      dealii::make_vectorized_array<Number>(0.0);
        enrichment[side] =
          phi_tilde[side] ? psi[side] * phi_tilde[side]->get_value(q) :
                            dealii::make_vectorized_array<Number>(0.0);
        total[side]           = phi_bar[side]->get_value(q) + enrichment[side];
        normal_velocity[side] = fer.get_velocity_value_face(face, side == 0, q) * normal;
      }

      scalar const flux_enrichment = convective_flux_enriched(enrichment[0],
                                                              enrichment[1],
                                                              normal_velocity[0],
                                                              normal_velocity[1]);
      scalar const flux_total =
        convective_flux_enriched(total[0], total[1], normal_velocity[0], normal_velocity[1]);

      // v_bar rows: + flux on e-, - flux on e+
      phi_bar[0]->submit_value(flux_enrichment, q);
      phi_bar[1]->submit_value(-flux_enrichment, q);

      // psi v_tilde rows of enriched sides
      if(phi_tilde[0])
        phi_tilde[0]->submit_value(psi[0] * flux_total, q);
      if(phi_tilde[1])
        phi_tilde[1]->submit_value(-psi[1] * flux_total, q);
    }

    for(unsigned int side = 0; side < 2; ++side)
    {
      phi_bar[side]->integrate_scatter(dealii::EvaluationFlags::values, dst[0]);
      if(phi_tilde[side])
        phi_tilde[side]->integrate_scatter(dealii::EvaluationFlags::values, dst[1]);
    }
  }
}

template<int dim, typename Number>
void
Operator<dim, Number>::boundary_face_loop_convective_enriched(
  dealii::MatrixFree<dim, Number> const &       matrix_free_en,
  std::vector<VectorType> &                     dst,
  BlockVectorType const &                       src,
  std::pair<unsigned int, unsigned int> const & face_range) const
{
  typedef dealii::FEFaceEvaluation<dim, -1, 0, 1, Number> FaceIntegratorScalar;

  FunctionEnrichmentRANS<dim, Number> const & fer = *this->function_enrichment_rans;

  // boundary faces of enriched cells
  if(matrix_free_en.get_face_active_fe_index(face_range, true) != fer.get_active_fe_index())
    return;

  unsigned int const i = variable_convective_enriched;
  unsigned int const r = fer.get_rans_index(i);

  FaceIntegratorScalar phi_bar(matrix_free_en,
                               true,
                               fer.get_dof_index_dg(),
                               fer.get_quad_index(),
                               0,
                               fer.get_active_fe_index());
  FaceIntegratorScalar phi_tilde(matrix_free_en,
                                 true,
                                 fer.get_dof_index_en(),
                                 fer.get_quad_index(),
                                 0,
                                 fer.get_active_fe_index());

  for(unsigned int face = face_range.first; face < face_range.second; ++face)
  {
    phi_bar.reinit(face);
    phi_tilde.reinit(face);
    phi_bar.gather_evaluate(src.block(0), dealii::EvaluationFlags::values);
    phi_tilde.gather_evaluate(src.block(1), dealii::EvaluationFlags::values);

    // condition of the application: Dirichlet (W+ = -W- + 2 g) or zero flux (W+ = W-)
    dealii::types::boundary_id const boundary_id = matrix_free_en.get_boundary_id(face);
    bool const                       dirichlet =
      this->boundary_descriptor_block[r]->get_boundary_type(boundary_id) ==
      ConvDiff::BoundaryType::Dirichlet;

    for(unsigned int q = 0; q < phi_bar.n_q_points; ++q)
    {
      scalar const psi        = fer.get_psi_face(i, face, true, q);
      scalar const enrichment = psi * phi_tilde.get_value(q);
      scalar const total_m    = phi_bar.get_value(q) + enrichment;

      // exterior values: homogeneous part for the enrichment (the Dirichlet data are in ExaDG's
      // convective term of W_bar), full condition for W_h
      scalar enrichment_p = enrichment;
      scalar total_p      = total_m;
      if(dirichlet)
      {
        scalar const g = FunctionEvaluator<0, dim, Number>::value(
          *(this->boundary_descriptor_block[r]->dirichlet_bc.find(boundary_id)->second),
          phi_bar.quadrature_point(q),
          time_convective_enriched);
        enrichment_p = -enrichment;
        total_p      = -total_m + 2.0 * g;
      }

      // exterior velocity = interior velocity on boundary faces (as ExaDG)
      scalar const normal_velocity =
        fer.get_velocity_value_face(face, true, q) * phi_bar.get_normal_vector(q);

      phi_bar.submit_value(
        convective_flux_enriched(enrichment, enrichment_p, normal_velocity, normal_velocity), q);
      phi_tilde.submit_value(
        psi * convective_flux_enriched(total_m, total_p, normal_velocity, normal_velocity), q);
    }

    phi_bar.integrate_scatter(dealii::EvaluationFlags::values, dst[0]);
    phi_tilde.integrate_scatter(dealii::EvaluationFlags::values, dst[1]);
  }
}

template<int dim, typename Number>
void
Operator<dim, Number>::apply_mass_operator(BlockVectorType & dst, BlockVectorType const & src) const
{
  // RANS variables: ExaDG's mass on the whole domain
  Base::apply_mass_operator(dst, src);

  if(not this->function_enrichment_rans)
    return;

  // enriched cells: complete rows of the 2x2 block mass (enrichment quadrature), overwrite the
  // bar block there (the DG mass is cell-local) and fill the tilde block
  auto const & mf_en = *this->function_enrichment_rans->get_matrix_free();
  for(unsigned int i = 0; i < this->function_enrichment_rans->n_variables(); ++i)
  {
    unsigned int const r = this->function_enrichment_rans->get_rans_index(i);
    unsigned int const e = this->n_blocks + i;

    VectorType src_bar_shadow, dst_bar_shadow;
    mf_en.initialize_dof_vector(src_bar_shadow, this->function_enrichment_rans->get_dof_index_dg());
    mf_en.initialize_dof_vector(dst_bar_shadow, this->function_enrichment_rans->get_dof_index_dg());
    this->function_enrichment_rans->copy_global_to_wall_layout(src.block(r), src_bar_shadow);

    this->function_enrichment_rans->apply_mass(
      i, dst_bar_shadow, dst.block(e), src_bar_shadow, src.block(e));
    this->function_enrichment_rans->copy_wall_layout_to_global(dst_bar_shadow, dst.block(r));
  }
}

template<int dim, typename Number>
void
Operator<dim, Number>::apply_mass_operator_add(BlockVectorType &       dst,
                                               BlockVectorType const & src) const
{
  if(not this->function_enrichment_rans)
  {
    Base::apply_mass_operator_add(dst, src);
    return;
  }

  // enrichment: the enriched rows overwrite, so the sum is formed with a temporary vector
  BlockVectorType tmp;
  this->initialize_dof_vector(tmp);
  apply_mass_operator(tmp, src);
  dst += tmp;
}

template<int dim, typename Number>
void
Operator<dim, Number>::apply_inverse_mass_operator(BlockVectorType &       dst,
                                                   BlockVectorType const & src) const
{
  unsigned int const n_enriched =
    this->function_enrichment_rans ? this->function_enrichment_rans->n_variables() : 0;

  // enriched variables: copy the enriched parts of src first (dst and src may be the same vector)
  std::vector<VectorType> src_bar_shadow(n_enriched), src_tilde(n_enriched);
  for(unsigned int i = 0; i < n_enriched; ++i)
  {
    this->function_enrichment_rans->get_matrix_free()->initialize_dof_vector(
      src_bar_shadow[i], this->function_enrichment_rans->get_dof_index_dg());
    this->function_enrichment_rans->copy_global_to_wall_layout(
      src.block(this->function_enrichment_rans->get_rans_index(i)), src_bar_shadow[i]);
    src_tilde[i] = src.block(this->n_blocks + i);
  }

  // RANS variables: ExaDG's inverse mass on the whole domain (overwritten on enriched cells)
  Base::apply_inverse_mass_operator(dst, src);

  // enriched cells: block inverse, overwrite the bar block there and fill the tilde block
  for(unsigned int i = 0; i < n_enriched; ++i)
  {
    unsigned int const r = this->function_enrichment_rans->get_rans_index(i);

    VectorType dst_bar_shadow;
    this->function_enrichment_rans->get_matrix_free()->initialize_dof_vector(
      dst_bar_shadow, this->function_enrichment_rans->get_dof_index_dg());

    this->function_enrichment_rans->apply_inverse_mass(
      i, dst_bar_shadow, dst.block(this->n_blocks + i), src_bar_shadow[i], src_tilde[i]);
    this->function_enrichment_rans->copy_wall_layout_to_global(dst_bar_shadow, dst.block(r));
  }
}

template<int dim, typename Number>
void
Operator<dim, Number>::rhs_additional(BlockVectorType & dst, double const time) const
{
  Base::rhs_additional(dst, time);

  // enrichment blocks of the RANS variables: no boundary or source terms of their own here, but
  // rhs() overwrites dst, so they are set to zero as well (otherwise the previous right-hand side
  // stays in them)
  for(unsigned int e = this->n_blocks; e < dst.n_blocks(); ++e)
    dst.block(e) = 0.0;
}

template<int dim, typename Number>
void
Operator<dim, Number>::apply_add_additional(BlockVectorType &       dst,
                                            BlockVectorType const & src) const
{
  Base::apply_add_additional(dst, src);

  // enrichment of RANS variables: block mass on the enriched cells
  apply_add_enriched_mass_correction(dst, src);
}

template<int dim, typename Number>
void
Operator<dim, Number>::apply_enrichment_preconditioner(BlockVectorType &       dst,
                                                       BlockVectorType const & src) const
{
  auto const & mf_en = *this->function_enrichment_rans->get_matrix_free();

  for(unsigned int i = 0; i < this->function_enrichment_rans->n_variables(); ++i)
  {
    unsigned int const r = this->function_enrichment_rans->get_rans_index(i);
    unsigned int const e = this->n_blocks + i;

    // W_tilde part of the block inverse mass with a zero bar part: S^+ src_tilde
    VectorType zero_bar, dst_bar;
    mf_en.initialize_dof_vector(zero_bar, this->function_enrichment_rans->get_dof_index_dg());
    mf_en.initialize_dof_vector(dst_bar, this->function_enrichment_rans->get_dof_index_dg());
    this->function_enrichment_rans->apply_inverse_mass(
      i, dst_bar, dst.block(e), zero_bar, src.block(e));

    // mass part of the operator: f M -> (1/f) M^{-1}
    Number const factor = this->combined_operator[r]->get_scaling_factor_mass_operator();
    if(factor > Number(0.0))
      dst.block(e) *= Number(1.0) / factor;
  }
}

template<int dim, typename Number>
void
Operator<dim, Number>::apply_add_enriched_mass_correction(BlockVectorType &       dst,
                                                          BlockVectorType const & src) const
{
  if(not this->function_enrichment_rans or
     rans_param.problem_type != ConvDiff::ProblemType::Unsteady)
    return;

  // mass with the block mass on the enriched cells (apply_mass_operator)
  BlockVectorType mass_block;
  this->initialize_dof_vector(mass_block);
  apply_mass_operator(mass_block, src);

  for(unsigned int i = 0; i < this->function_enrichment_rans->n_variables(); ++i)
  {
    unsigned int const r = this->function_enrichment_rans->get_rans_index(i);
    unsigned int const e = this->n_blocks + i;

    Number const factor = this->combined_operator[r]->get_scaling_factor_mass_operator();

    // (M_block - M) W: non-zero on the enriched cells only
    VectorType mass_standard;
    this->matrix_free->initialize_dof_vector(mass_standard, this->get_dof_index());
    this->mass_operator.apply(mass_standard, src.block(r));
    mass_block.block(r) -= mass_standard;

    dst.block(r).add(factor, mass_block.block(r));
    dst.block(e).equ(factor, mass_block.block(e));
  }
}

template<int dim, typename Number>
void
Operator<dim, Number>::initialize_dof_vector(BlockVectorType & src) const
{
  if(not this->function_enrichment_rans)
  {
    Base::initialize_dof_vector(src);
    return;
  }

  unsigned int const n_enriched = this->function_enrichment_rans->n_variables();

  src.reinit(this->n_blocks + n_enriched);
  for(unsigned int b = 0; b < this->n_blocks; ++b)
    this->matrix_free->initialize_dof_vector(src.block(b), this->get_dof_index());
  for(unsigned int i = 0; i < n_enriched; ++i)
    this->function_enrichment_rans->get_matrix_free()->initialize_dof_vector(
      src.block(this->n_blocks + i), this->function_enrichment_rans->get_dof_index_en());
  src.collect_sizes();
}

template<int dim, typename Number>
void
Operator<dim, Number>::apply_enrichment_projector(BlockVectorType & vector) const
{
  if(not this->function_enrichment_rans)
    return;

  for(unsigned int i = 0; i < this->function_enrichment_rans->n_variables(); ++i)
    this->function_enrichment_rans->apply_enrichment_projector(i,
                                                               vector.block(this->n_blocks + i),
                                                               vector.block(this->n_blocks + i));
}

template<int dim, typename Number>
void
Operator<dim, Number>::initialize_enrichment(BlockVectorType & solution) const
{
  if(not this->function_enrichment_rans)
    return;

  // right-hand side: int v W (all cells: identity after the inverse mass), wall law on the
  // enriched cells (v_bar and psi v_tilde rows)
  BlockVectorType rhs;
  initialize_dof_vector(rhs);
  for(unsigned int b = 0; b < this->n_blocks; ++b)
    this->mass_operator.apply(rhs.block(b), solution.block(b));

  auto const & mf_en = *this->function_enrichment_rans->get_matrix_free();
  for(unsigned int i = 0; i < this->function_enrichment_rans->n_variables(); ++i)
  {
    unsigned int const r = this->function_enrichment_rans->get_rans_index(i);
    unsigned int const e = this->n_blocks + i;

    VectorType rhs_bar_shadow;
    mf_en.initialize_dof_vector(rhs_bar_shadow, this->function_enrichment_rans->get_dof_index_dg());
    this->function_enrichment_rans->apply_mass_wall_law_target(i, rhs_bar_shadow, rhs.block(e));
    this->function_enrichment_rans->copy_wall_layout_to_global(rhs_bar_shadow, rhs.block(r));
  }

  // block inverse mass
  apply_inverse_mass_operator(solution, rhs);
}

template<int dim, typename Number>
void
Operator<dim, Number>::project_enrichment_history(BlockVectorType & solution) const
{
  if(not this->function_enrichment_rans)
    return;

  // right-hand side: int v_bar W_old (all cells), int psi_new v_tilde W_old (enriched cells)
  BlockVectorType rhs;
  initialize_dof_vector(rhs);
  for(unsigned int b = 0; b < this->n_blocks; ++b)
    this->mass_operator.apply(rhs.block(b), solution.block(b));

  auto const & mf_en = *this->function_enrichment_rans->get_matrix_free();
  for(unsigned int i = 0; i < this->function_enrichment_rans->n_variables(); ++i)
  {
    unsigned int const r = this->function_enrichment_rans->get_rans_index(i);
    unsigned int const e = this->n_blocks + i;

    VectorType bar_shadow, rhs_bar_shadow;
    mf_en.initialize_dof_vector(bar_shadow, this->function_enrichment_rans->get_dof_index_dg());
    mf_en.initialize_dof_vector(rhs_bar_shadow, this->function_enrichment_rans->get_dof_index_dg());
    this->function_enrichment_rans->copy_global_to_wall_layout(solution.block(r), bar_shadow);

    // trial function with psi_old, test function with psi_new
    this->function_enrichment_rans->apply_mass_old_to_new(
      i, rhs_bar_shadow, rhs.block(e), bar_shadow, solution.block(e));
    this->function_enrichment_rans->copy_wall_layout_to_global(rhs_bar_shadow, rhs.block(r));
  }

  // block inverse mass with psi_new
  apply_inverse_mass_operator(solution, rhs);
}

template<int dim, typename Number>
void
Operator<dim, Number>::set_enrichment_turbulent_kinetic_energy(
  BlockVectorType const & solution) const
{
  if(not this->function_enrichment_rans)
    return;

  bool const k_logarithmic = rans_param.turbulence_model_data.positivity_preserving_limiter[0] ==
                             PositivityPreservingLimiter::LogarithmicTransportVariable;
  this->function_enrichment_rans->set_turbulent_kinetic_energy(solution.block(0), k_logarithmic);
}

template<int dim, typename Number>
void
Operator<dim, Number>::get_solution_for_output(BlockVectorType &       dst,
                                               BlockVectorType const & src) const
{
  Base::get_solution_for_output(dst, src);

  if(not this->function_enrichment_rans)
    return;

  // enriched variable: + nodal values of psi W_tilde on the enriched cells (0 elsewhere), the
  // same nodal field as in update_eddy_viscosity()
  for(unsigned int i = 0; i < this->function_enrichment_rans->n_variables(); ++i)
  {
    VectorType nodal;
    this->matrix_free->initialize_dof_vector(nodal, this->get_dof_index());
    this->function_enrichment_rans->compute_enrichment_nodal(i,
                                                             nodal,
                                                             src.block(this->n_blocks + i));
    dst.block(this->function_enrichment_rans->get_rans_index(i)) += nodal;
  }
}

#ifdef EXADG_DEBUG
template<int dim, typename Number>
void
Operator<dim, Number>::apply_add_turbulence_jacobian_part(BlockVectorType &       dst,
                                                          BlockVectorType const & src,
                                                          unsigned int const      part) const
{
  turbulence_source_operator.apply_add_newton_implicit_part(dst, src, part);
}

template<int dim, typename Number>
void
Operator<dim, Number>::request_omega_balance(std::vector<double> const & x_stations,
                                             unsigned int const          time_step) const
{
  turbulence_source_operator.request_omega_balance(x_stations, time_step);
}

template<int dim, typename Number>
void
Operator<dim, Number>::print_enrichment_wall_diagnostics(BlockVectorType const & solution,
                                                         unsigned int const time_step_number) const
{
  if(not this->function_enrichment_rans)
    return;

  for(unsigned int i = 0; i < this->function_enrichment_rans->n_variables(); ++i)
    this->function_enrichment_rans->print_wall_diagnostics(
      i,
      solution.block(this->function_enrichment_rans->get_rans_index(i)),
      solution.block(this->n_blocks + i),
      time_step_number);
}
#endif

template class Operator<2, float>;
template class Operator<2, double>;

template class Operator<3, float>;
template class Operator<3, double>;

} // namespace RANS
} // namespace ExaDG
