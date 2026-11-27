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

namespace ExaDG
{
namespace RANS
{
template<int dim, typename Number>
Operator<dim, Number>::Operator(
  std::shared_ptr<Grid<dim> const>                         grid,
  std::shared_ptr<dealii::Mapping<dim> const>              mapping,
  std::shared_ptr<MultigridMappings<dim, Number>> const    multigrid_mappings,
  std::shared_ptr<ConvDiff::BoundaryDescriptor<dim> const> boundary_descriptor,
  std::shared_ptr<ConvDiff::FieldFunctions<dim> const>     field_functions,
  ConvDiff::Parameters const &                             param,
  std::string const &                                      field,
  MPI_Comm const &                                         mpi_comm)
  : Base(grid,
         mapping,
         multigrid_mappings,
         boundary_descriptor,
         field_functions,
         param,
         field,
         mpi_comm)
{
  // eddy viscosity: one component, same polynomial degree as the transport variables
  fe_eddy_viscosity =
    create_finite_element<dim>(ElementType::Hypercube, true, 1, this->param.degree);
  dof_handler_eddy_viscosity =
    std::make_shared<dealii::DoFHandler<dim>>(*this->grid->triangulation);

  dealii::QGaussLobatto<dim> const check_quad(this->param.degree + 1);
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
    std::make_shared<dealii::QGaussLobatto<dim>>(this->param.degree + 1);
  matrix_free_data.insert_quadrature(*quadrature_eddy_velocity, get_quad_name_eddy_velocity());
}

template<int dim, typename Number>
void
Operator<dim, Number>::setup_operators_additional()
{
  AssertThrow(not this->param.use_overintegration,
              dealii::ExcMessage("Overintegration is not implemented in combination with the turbulence source terms."));

  AssertThrow(this->param.problem_type == ConvDiff::ProblemType::Unsteady and
                this->param.temporal_discretization == ConvDiff::TemporalDiscretization::BDF,
              dealii::ExcMessage("Turbulence model: only unsteady problems with BDF time integration are implemented (no explicit Runge-Kutta, no steady solver)."));

  // CellDirichlet: the penalty is part of the BDF combined operator only (stiff, lambda ~ 1/dt);
  // multigrid level operators do not get lambda
  bool has_cell_dirichlet = false;
  for(unsigned int b = 0; b < this->n_blocks; ++b)
    has_cell_dirichlet = has_cell_dirichlet or not this->boundary_descriptor_block[b]->cell_dirichlet_bc.empty();

  if(has_cell_dirichlet)
  {
    AssertThrow(this->param.problem_type == ConvDiff::ProblemType::Unsteady and
                  this->param.temporal_discretization == ConvDiff::TemporalDiscretization::BDF,
                dealii::ExcMessage("CellDirichlet boundary: only unsteady problems with BDF time integration are implemented."));
    AssertThrow(this->param.preconditioner != ConvDiff::Preconditioner::Multigrid,
                dealii::ExcMessage("CellDirichlet boundary: multigrid preconditioner not implemented (use BlockJacobi)."));
  }

  // turbulence model (eddy viscosity)
  turbulence_model_ptr->diffusivity = this->param.diffusivity;

  turbulence_model_ptr->initialize(*this->matrix_free,
                                   this->param.turbulence_model_data,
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
  turbulence_source_kernel_data.turbulence_model_data    = this->param.turbulence_model_data;
  turbulence_source_kernel_data.diffusivity              = this->param.diffusivity;
  turbulence_source_kernel_data.k_log =
    this->param.turbulence_model_data.positivity_preserving_limiter[0] ==
    PositivityPreservingLimiter::LogarithmicTransportVariable;
  turbulence_source_kernel_data.omega_log =
    this->param.turbulence_model_data.positivity_preserving_limiter[1] ==
    PositivityPreservingLimiter::LogarithmicTransportVariable;

  turbulence_source_kernel_data.production_implicit =
    this->param.treatment_of_production == ConvDiff::TreatmentOfProduction::Implicit;
  turbulence_source_kernel_data.dissipation_implicit =
    this->param.treatment_of_dissipation == ConvDiff::TreatmentOfDissipation::Implicit;
  turbulence_source_kernel_data.square_gradient_implicit =
    this->param.treatment_of_square_gradient == ConvDiff::TreatmentOfSquareGradient::Implicit;
  turbulence_source_kernel_data.cross_diffusion_implicit =
    turbulence_model_ptr->get_eddy_viscosity_evaluator().get_model().has_cross_diffusion() and
    this->param.treatment_of_cross_diffusion == ConvDiff::TreatmentOfCrossDiffusion::Implicit;
  turbulence_source_kernel_data.viscosity_implicit =
    this->param.treatment_of_variable_viscosity == ConvDiff::TreatmentOfVariableViscosity::Implicit;

  turbulence_source_kernel_data.eddy_viscosity_factor = eddy_viscosity_factor;
  turbulence_source_kernel_data.IP_factor             = this->param.IP_factor;

  turbulence_source_kernel_data.bc = this->boundary_descriptor_block;

  turbulence_source_kernel = std::make_shared<Operators::TurbulenceSourceKernel<dim, Number>>();
  turbulence_source_kernel->turbulence_model_ptr = turbulence_model_ptr;
  turbulence_source_kernel->reinit(*this->matrix_free,
                                   turbulence_source_kernel_data,
                                   this->get_quad_index());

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
    this->param.implement_block_diagonal_preconditioner_matrix_free and
    turbulence_source_operator.has_implicit_terms();

  if(not use_turbulence_block_jacobi)
    return nullptr;

  Elementwise::IterativeSolverData solver_data;
  solver_data.solver_type = this->param.solver_block_diagonal;
  solver_data.solver_data = this->param.solver_data_block_diagonal;

  return std::make_shared<TurbulenceBlockJacobiPreconditioner<dim, Number>>(
    *this->combined_operator[block],
    turbulence_source_operator,
    block,
    this->param.preconditioner_block_diagonal,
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
  AssertThrow(this->param.diffusive_problem(),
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
    AssertThrow(this->param.treatment_of_variable_viscosity ==
                  ConvDiff::TreatmentOfVariableViscosity::Implicit,
                dealii::ExcMessage("Enrichment of RANS variables requires "
                                   "TreatmentOfVariableViscosity::Implicit."));

    // molecular diffusion of the enriched variables switched off on the enriched cells
    if(this->param.diffusive_problem() and not this->combined_operator.empty())
      for(unsigned int i = 0; i < this->function_enrichment_rans->n_variables(); ++i)
      {
        auto const fer = this->function_enrichment_rans;
        this->combined_operator[fer->get_rans_index(i)]->set_diffusion_mask(
          [fer](dealii::types::global_cell_index const index) { return fer->is_enriched_cell(index); });
      }

    // preconditioner of the W_tilde blocks
    this->block_preconditioner.set_enrichment_preconditioner(
      [this](BlockVectorType & dst, BlockVectorType const & src) {
        this->apply_enrichment_preconditioner(dst, src);
      });
  }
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
    get_combined_operator(b)->set_cell_dirichlet_penalty(this->param.cell_dirichlet_penalty_factor / dt);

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
Operator<dim, Number>::create_combined_operator() const
{
  return std::make_shared<CombinedOperator<dim, Number>>();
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
#endif

template class Operator<2, float>;
template class Operator<2, double>;

template class Operator<3, float>;
template class Operator<3, double>;

} // namespace RANS
} // namespace ExaDG
