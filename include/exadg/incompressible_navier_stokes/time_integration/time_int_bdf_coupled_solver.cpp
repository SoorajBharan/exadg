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

#include <exadg/incompressible_navier_stokes/spatial_discretization/operator_coupled.h>
#include <exadg/incompressible_navier_stokes/time_integration/time_int_bdf_coupled_solver.h>
#include <exadg/incompressible_navier_stokes/user_interface/parameters.h>
#include <exadg/time_integration/push_back_vectors.h>
#include <exadg/time_integration/time_step_calculation.h>
#include <exadg/utilities/print_solver_results.h>

namespace ExaDG
{
namespace IncNS
{
template<int dim, typename Number>
TimeIntBDFCoupled<dim, Number>::TimeIntBDFCoupled(
  std::shared_ptr<Operator>                       operator_in,
  std::shared_ptr<HelpersALE<dim, Number> const>  helpers_ale_in,
  std::shared_ptr<PostProcessorInterface<Number>> postprocessor_in,
  Parameters const &                              param_in,
  MPI_Comm const &                                mpi_comm_in,
  bool const                                      is_test_in)
  : Base(operator_in, helpers_ale_in, postprocessor_in, param_in, mpi_comm_in, is_test_in),
    pde_operator(operator_in),
    solution(this->order),
    iterations({0, {0, 0}}),
    iterations_penalty({0, 0}),
    scaling_factor_continuity(1.0),
    characteristic_element_length(1.0),
    velocity_enrichment(this->order)
{
}

template<int dim, typename Number>
void
TimeIntBDFCoupled<dim, Number>::allocate_vectors()
{
  TimeIntBDF<dim, Number>::allocate_vectors();

  // solution
  for(unsigned int i = 0; i < solution.size(); ++i)
    pde_operator->initialize_block_vector_velocity_pressure(solution[i]);
  pde_operator->initialize_block_vector_velocity_pressure(solution_np);

  // wall enrichment
  if(this->param.wall_enrichment_enabled)
  {
    for(unsigned int i = 0; i < velocity_enrichment.size(); ++i)
      pde_operator->initialize_vector_enrichment(velocity_enrichment[i]);
    pde_operator->initialize_vector_enrichment(velocity_enrichment_np);

    initialize_velocity_enriched(velocity_momentum);
    initialize_velocity_enriched(velocity_momentum_hat);

    if(this->param.convective_problem() and
       this->param.treatment_of_convective_term == TreatmentOfConvectiveTerm::Explicit)
    {
      convective_history.resize(this->vec_convective_term.size());
      for(unsigned int i = 0; i < convective_history.size(); ++i)
        initialize_velocity_enriched(convective_history[i]);
      initialize_velocity_enriched(convective_history_np);
    }
  }
}

template<int dim, typename Number>
void
TimeIntBDFCoupled<dim, Number>::get_vectors_for_transfer(
  std::vector<VectorType *> & vectors_velocity,
  std::vector<VectorType *> & vectors_pressure)
{ 
  // vectors of the base class (explicit convective term)
  Base::get_vectors_for_transfer(vectors_velocity, vectors_pressure);

  // solution = (velocity, pressure): block 0 lives on dof_handler_u, block 1 on dof_handler_p
  for(unsigned int i = 0; i < solution.size(); ++i)
  {
    vectors_velocity.push_back(&solution[i].block(0));
    vectors_pressure.push_back(&solution[i].block(1));
  }
  vectors_velocity.push_back(&solution_np.block(0));
  vectors_pressure.push_back(&solution_np.block(1));

  // wall enrichment: convective term history in velocity space, block 0 (U_bar)
  if(this->param.wall_enrichment_enabled and this->param.convective_problem() and this->param.treatment_of_convective_term == TreatmentOfConvectiveTerm::Explicit)
  {
    for(unsigned int i = 0; i < convective_history.size(); ++i)
    {
      vectors_velocity.push_back(&convective_history[i].block(0));
    }
    vectors_velocity.push_back(&convective_history_np.block(0));
  }
}

template<int dim, typename Number>
void
TimeIntBDFCoupled<dim, Number>::get_vectors_enrichment_for_transfer(
  std::vector<VectorType *> & vectors_enrichment)
{
  if(not this->param.wall_enrichment_enabled)
    return;

  // U_tilde: history and t_{n+1}
  for(unsigned int i = 0; i < velocity_enrichment.size(); ++i)
  {
    vectors_enrichment.push_back(&velocity_enrichment[i]);
  }
  vectors_enrichment.push_back(&velocity_enrichment_np);

  // U_tilde of the convective term history (velocity space), see allocate_vectors()
  if(this->param.convective_problem() and
     this->param.treatment_of_convective_term == TreatmentOfConvectiveTerm::Explicit)
  {
    for(unsigned int i = 0; i < convective_history.size(); ++i)
    {
      vectors_enrichment.push_back(&convective_history[i].block(1));
    }
    vectors_enrichment.push_back(&convective_history_np.block(1));
  }
}

template<int dim, typename Number>
void
TimeIntBDFCoupled<dim, Number>::get_vectors_enrichment_pairs(
  std::vector<std::pair<VectorType *, VectorType *>> & pairs)
{
  if(not this->param.wall_enrichment_enabled)
    return;

  // solution history and t_{n+1}: U_bar in block 0 of the solution, U_tilde separately
  for(unsigned int i = 0; i < velocity_enrichment.size(); ++i)
    pairs.emplace_back(&solution[i].block(0), &velocity_enrichment[i]);
  pairs.emplace_back(&solution_np.block(0), &velocity_enrichment_np);

  // convective term history (velocity space)
  if(this->param.convective_problem() and
     this->param.treatment_of_convective_term == TreatmentOfConvectiveTerm::Explicit)
  {
    for(unsigned int i = 0; i < convective_history.size(); ++i)
      pairs.emplace_back(&convective_history[i].block(0), &convective_history[i].block(1));
    pairs.emplace_back(&convective_history_np.block(0), &convective_history_np.block(1));
  }
}

template<int dim, typename Number>
void
TimeIntBDFCoupled<dim, Number>::initialize_velocity_enriched(BlockVectorType & velocity) const
{
  velocity.reinit(2);
  pde_operator->initialize_vector_velocity(velocity.block(0));
  pde_operator->initialize_vector_enrichment(velocity.block(1));
  velocity.collect_sizes();
}

template<int dim, typename Number>
void
TimeIntBDFCoupled<dim, Number>::get_velocity_enriched(BlockVectorType &  velocity,
                                                      unsigned int const i) const
{
  velocity.block(0) = solution[i].block(0);
  velocity.block(1) = velocity_enrichment[i];
}

template<int dim, typename Number>
void
TimeIntBDFCoupled<dim, Number>::initialize_current_solution()
{
  if(this->param.ale_formulation)
    this->helpers_ale->move_grid(this->get_time());

  pde_operator->prescribe_initial_conditions(solution[0].block(0),
                                             solution[0].block(1),
                                             this->get_time());

  // wall enrichment: the initial condition is a polynomial velocity
  if(this->param.wall_enrichment_enabled)
    velocity_enrichment[0] = 0.0;
}

template<int dim, typename Number>
void
TimeIntBDFCoupled<dim, Number>::initialize_former_multistep_dof_vectors()
{
  // note that the loop begins with i=1! (we could also start with i=0 but this is not necessary)
  for(unsigned int i = 1; i < solution.size(); ++i)
  {
    if(this->param.ale_formulation)
      this->helpers_ale->move_grid(this->get_previous_time(i));

    pde_operator->prescribe_initial_conditions(solution[i].block(0),
                                               solution[i].block(1),
                                               this->get_previous_time(i));

    if(this->param.wall_enrichment_enabled)
      velocity_enrichment[i] = 0.0;
  }
}

template<int dim, typename Number>
void
TimeIntBDFCoupled<dim, Number>::setup_derived()
{
  Base::setup_derived();

  // scaling factor continuity equation:
  // Calculate characteristic element length h
  characteristic_element_length = pde_operator->get_characteristic_element_length();

  // wall enrichment: initial convective history (U_tilde = 0 at the start -> standard form)
  if(this->param.wall_enrichment_enabled and this->param.convective_problem() and
     this->param.treatment_of_convective_term == TreatmentOfConvectiveTerm::Explicit)
  {
    BlockVectorType velocity;
    initialize_velocity_enriched(velocity);

    get_velocity_enriched(velocity, 0);
    compute_convective_history_entry(convective_history[0], velocity, this->get_time(), false);

    if(this->param.start_with_low_order == false)
      for(unsigned int i = 1; i < convective_history.size(); ++i)
      {
        get_velocity_enriched(velocity, i);
        compute_convective_history_entry(convective_history[i],
                                         velocity,
                                         this->get_previous_time(i),
                                         false);
      }
  }
}

template<int dim, typename Number>
typename TimeIntBDFCoupled<dim, Number>::VectorType const &
TimeIntBDFCoupled<dim, Number>::get_velocity() const
{
  return solution[0].block(0);
}

template<int dim, typename Number>
typename TimeIntBDFCoupled<dim, Number>::VectorType const &
TimeIntBDFCoupled<dim, Number>::get_velocity(unsigned int i) const
{
  return solution[i].block(0);
}

template<int dim, typename Number>
typename TimeIntBDFCoupled<dim, Number>::VectorType const &
TimeIntBDFCoupled<dim, Number>::get_velocity_np() const
{
  return solution_np.block(0);
}

template<int dim, typename Number>
typename TimeIntBDFCoupled<dim, Number>::VectorType const &
TimeIntBDFCoupled<dim, Number>::get_pressure() const
{
  return solution[0].block(1);
}

template<int dim, typename Number>
typename TimeIntBDFCoupled<dim, Number>::VectorType const &
TimeIntBDFCoupled<dim, Number>::get_pressure_np() const
{
  return solution_np.block(1);
}

template<int dim, typename Number>
typename TimeIntBDFCoupled<dim, Number>::VectorType const &
TimeIntBDFCoupled<dim, Number>::get_pressure(unsigned int i) const
{
  return solution[i].block(1);
}

template<int dim, typename Number>
void
TimeIntBDFCoupled<dim, Number>::set_velocity(VectorType const & velocity_in, unsigned int const i)
{
  solution[i].block(0) = velocity_in;
}

template<int dim, typename Number>
void
TimeIntBDFCoupled<dim, Number>::set_pressure(VectorType const & pressure_in, unsigned int const i)
{
  solution[i].block(1) = pressure_in;
}

template<int dim, typename Number>
void
TimeIntBDFCoupled<dim, Number>::do_timestep_solve()
{
  dealii::Timer timer;
  timer.restart();

  // wall enrichment: the coupled (U_bar, U_tilde, p) system is solved from time step 2 on, when
  // u_tau has been computed from a velocity field; before, U_tilde = 0 and the polynomial
  // solver is used
  enrichment_coupling = this->param.wall_enrichment_enabled and this->get_time_step_number() > 1;

  if(enrichment_coupling)
  {
    pde_operator->precompute_schur_matrices();

    // rewrite the history, computed with the previous u_tau, in the current enrichment space
    // (thesis Eq. 6.14)
    BlockVectorType velocity;
    initialize_velocity_enriched(velocity);
    for(unsigned int i = 0; i < solution.size(); ++i)
    {
      get_velocity_enriched(velocity, i);
      pde_operator->project_enrichment_history(velocity);
      solution[i].block(0)   = velocity.block(0);
      velocity_enrichment[i] = velocity.block(1);
    }

    for(unsigned int i = 0; i < convective_history.size(); ++i)
      pde_operator->project_enrichment_history(convective_history[i]);
  }

  // extrapolate old solutions to obtain a good initial guess for the solver, or
  // to update the viscosity model or the penalty parameters based on this
  // extrapolated solution
  if(this->use_extrapolation)
  {
    solution_np.equ(this->extra.get_beta(0), solution[0]);
    for(unsigned int i = 1; i < solution.size(); ++i)
      solution_np.add(this->extra.get_beta(i), solution[i]);

    if(this->param.wall_enrichment_enabled)
    {
      velocity_enrichment_np.equ(this->extra.get_beta(0), velocity_enrichment[0]);
      for(unsigned int i = 1; i < velocity_enrichment.size(); ++i)
        velocity_enrichment_np.add(this->extra.get_beta(i), velocity_enrichment[i]);
    }
  }
  else if(this->param.apply_penalty_terms_in_postprocessing_step == true)
  {
    AssertThrow(not this->param.wall_enrichment_enabled,
                dealii::ExcMessage("Wall enrichment: the coupled solver requires extrapolation "
                                   "of the initial guess."));

    solution_np = solution_last_iter;
  }

  // explicit viscosity update
  if(this->param.viscous_problem() and this->param.viscosity_is_variable() and
     this->param.treatment_of_variable_viscosity == TreatmentOfVariableViscosity::Explicit)
  {
    dealii::Timer timer_viscosity_update;
    timer_viscosity_update.restart();

    if(enrichment_coupling)
    {
      BlockVectorType velocity;
      initialize_velocity_enriched(velocity);
      velocity.block(0) = solution_np.block(0);
      velocity.block(1) = velocity_enrichment_np;
      pde_operator->update_viscosity_enriched(velocity);
    } 
    else {
      pde_operator->update_viscosity(solution_np.block(0));
    }

    if(this->print_solver_info() and not(this->is_test))
    {
      this->pcout << std::endl << "Update of variable viscosity:";
      print_wall_time(this->pcout, timer_viscosity_update.wall_time());
    }
  }

  // Update divergence and continuity penalty operator in case
  // that these terms are added to the monolithic system of equations.
  if(this->param.apply_penalty_terms_in_postprocessing_step == false)
  {
    if(this->param.use_divergence_penalty == true)
    {
      pde_operator->update_divergence_penalty_operator(solution_np.block(0));
    }
    if(this->param.use_continuity_penalty == true)
    {
      pde_operator->update_continuity_penalty_operator(solution_np.block(0));
    }
  }

  // update scaling factor of continuity equation
  if(this->param.use_scaling_continuity == true)
  {
    if(this->param.enable_adaptivity)
      characteristic_element_length = pde_operator->get_characteristic_element_length();
    scaling_factor_continuity = this->param.scaling_factor_continuity *
                                characteristic_element_length / this->get_time_step_size();
    pde_operator->set_scaling_factor_continuity(scaling_factor_continuity);
  }
  else // use_scaling_continuity == false
  {
    scaling_factor_continuity = 1.0;
  }

  // calculate auxiliary variable p^{*} = 1/scaling_factor * p
  solution_np.block(1) *= 1.0 / scaling_factor_continuity;

  ++time_steps_since_preconditioner_update;

  bool const update_preconditioner =
    this->param.update_preconditioner_coupled and
    (this->time_step_number == 1 or
     time_steps_since_preconditioner_update >=
       this->param.update_preconditioner_coupled_every_time_steps or
     this->rebuild_preconditioner_after_restart);

  if(update_preconditioner)
  {
    time_steps_since_preconditioner_update = 0;
    this->rebuild_preconditioner_after_restart = false;
  }

  if(enrichment_coupling)
  {
    // (U_bar, U_tilde, p^*) coupled system, u_h = \bar{u}_h + \psi \tilde{u}_h
    solve_coupled_system_enriched();
  }
  else
  {
    // calculate Sum_i (alpha_i/dt * u_i) and store
    VectorType sum_alphai_ui(solution[0].block(0));
    sum_alphai_ui.equ(this->bdf.get_alpha(0) / this->get_time_step_size(), solution[0].block(0));
    for(unsigned int i = 1; i < solution.size(); ++i)
    {
      sum_alphai_ui.add(this->bdf.get_alpha(i) / this->get_time_step_size(), solution[i].block(0));
    }

    // Update the convective term when using an ALE formulation
    if(this->param.convective_problem() and
       this->param.treatment_of_convective_term == TreatmentOfConvectiveTerm::Explicit)
    {
      if(this->param.ale_formulation)
      {
        // evaluate convective term for all previous times since the mesh has been updated
        for(unsigned int i = 0; i < this->vec_convective_term.size(); ++i)
        {
          // in a general setting, we only know the boundary conditions at time t_{n+1}
          pde_operator->evaluate_convective_term(this->vec_convective_term[i],
                                                 solution[i].block(0),
                                                 this->get_next_time());
        }
      }
    }

    if(this->param.nonlinear_problem_has_to_be_solved())
    {
      VectorType rhs(sum_alphai_ui);
      pde_operator->apply_mass_operator(rhs, sum_alphai_ui);
      if(this->param.right_hand_side)
        pde_operator->evaluate_add_body_force_term(rhs, this->get_next_time());

      // Add the convective term to the right-hand side of the equations
      // if the convective term is treated explicitly (additive decomposition):
      // add extrapolation of convective term to the rhs (-> minus sign!)
      if(this->param.convective_problem() and
         this->param.treatment_of_convective_term == TreatmentOfConvectiveTerm::Explicit)
      {
        for(unsigned int i = 0; i < this->vec_convective_term.size(); ++i)
          rhs.add(-this->extra.get_beta(i), this->vec_convective_term[i]);
      }

      // Newton solver
      auto const iter =
        pde_operator->solve_nonlinear_problem(solution_np,
                                              rhs,
                                              update_preconditioner,
                                              this->get_next_time(),
                                              this->get_scaling_factor_time_derivative_term());

      iterations.first += 1;
      std::get<0>(iterations.second) += std::get<0>(iter);
      std::get<1>(iterations.second) += std::get<1>(iter);

      // write output
      if(this->print_solver_info() and not(this->is_test))
      {
        this->pcout << std::endl << "Solve nonlinear problem:";
        print_solver_info_nonlinear(this->pcout,
                                    std::get<0>(iter),
                                    std::get<1>(iter),
                                    timer.wall_time());
      }
    }
    else // linear problem
    {
      BlockVectorType rhs_vector;
      pde_operator->initialize_block_vector_velocity_pressure(rhs_vector);

      // calculate rhs vector for the Stokes problem, i.e., the convective term is neglected in this
      // step
      pde_operator->rhs_stokes_problem(rhs_vector, this->get_next_time());

      // Add the convective term to the right-hand side of the equations
      // if the convective term is treated explicitly (additive decomposition):
      // add extrapolation of convective term to the rhs (-> minus sign!)
      if(this->param.convective_problem() and
         this->param.treatment_of_convective_term == TreatmentOfConvectiveTerm::Explicit)
      {
        for(unsigned int i = 0; i < this->vec_convective_term.size(); ++i)
          rhs_vector.block(0).add(-this->extra.get_beta(i), this->vec_convective_term[i]);
      }

      // apply mass operator to sum_alphai_ui and add to rhs vector
      pde_operator->apply_mass_operator_add(rhs_vector.block(0), sum_alphai_ui);

      unsigned int const n_iter =
        pde_operator->solve_linear_stokes_problem(solution_np,
                                                  rhs_vector,
                                                  update_preconditioner,
                                                  this->get_scaling_factor_time_derivative_term());

      iterations.first += 1;
      std::get<1>(iterations.second) += n_iter;

      // write output
      if(this->print_solver_info() and not(this->is_test))
      {
        this->pcout << std::endl << "Solve linear problem:";
        print_solver_info_linear(this->pcout, n_iter, timer.wall_time());
      }
    }
  }

  // reconstruct pressure solution p from auxiliary variable p^{*}: p = scaling_factor * p^{*}
  solution_np.block(1) *= scaling_factor_continuity;

  // special case: pressure level is undefined
  // Adjust the pressure level in order to allow a calculation of the pressure error.
  // This is necessary because otherwise the pressure solution moves away from the exact solution.
  pde_operator->adjust_pressure_level_if_undefined(solution_np.block(1), this->get_next_time());

  if(this->store_solution and this->param.apply_penalty_terms_in_postprocessing_step == true)
  {
    solution_last_iter = solution_np;
  }

  this->timer_tree->insert({"Timeloop", "Coupled system"}, timer.wall_time());

  // If the penalty terms are applied in a postprocessing step
  if(this->param.apply_penalty_terms_in_postprocessing_step == true)
  {
    if(this->param.use_divergence_penalty == true or this->param.use_continuity_penalty == true)
    {
      timer.restart();

      if(enrichment_coupling)
        penalty_step_enriched();
      else
        penalty_step();

      this->timer_tree->insert({"Timeloop", "Penalty step"}, timer.wall_time());
    }
  }

  if(this->param.wall_enrichment_enabled)
  {
    BlockVectorType velocity;
    initialize_velocity_enriched(velocity);
    velocity.block(0) = solution_np.block(0);
    velocity.block(1) = velocity_enrichment_np;

    pde_operator->compute_total_velocity(this->velocity_total, velocity);
  }

  timer.restart();

  // evaluate convective term once solution_np is known
  if(this->param.convective_problem() and
     this->param.treatment_of_convective_term == TreatmentOfConvectiveTerm::Explicit)
  {
    if(this->param.ale_formulation == false) // Eulerian case
    {
      if(this->param.wall_enrichment_enabled)
      {
        // w_np = M^{-1} C(u_h); enriched form once the coupling is active in this step
        BlockVectorType velocity;
        initialize_velocity_enriched(velocity);
        velocity.block(0) = solution_np.block(0);
        velocity.block(1) = velocity_enrichment_np;

        compute_convective_history_entry(convective_history_np,
                                         velocity,
                                         this->get_next_time(),
                                         enrichment_coupling);
      }
      else
      {
        pde_operator->evaluate_convective_term(this->convective_term_np,
                                               solution_np.block(0),
                                               this->get_next_time());
      }
    }
  }

  this->timer_tree->insert({"Timeloop", "Coupled system"}, timer.wall_time());
}

template<int dim, typename Number>
void
TimeIntBDFCoupled<dim, Number>::solve_coupled_system_enriched()
{
  dealii::Timer timer;
  timer.restart();

  /*
   * BDF time step for X = (U_bar, U_tilde, p^*), u_h = \bar{u}_h + \psi \tilde{u}_h: for all
   * v_h = \bar{v}_h + \psi \tilde{v}_h and q_h
   *
   *   \gamma_0/\Delta t (v_h, u_h) + a_\nu(v_h, u_h) [+ c(v_h; u_h)] + s_c G(v_h; p^*)
   *     = (v_h, \sum_i \alpha_i/\Delta t u_h^{n-i} [- \sum_i \beta_i w^{n-i}]) + (v_h, f)
   *   - s_c D(q_h; u_h) = 0,
   *
   * with the convective term implicit (Newton) or explicit (w = M^{-1} C(u_h), velocity space),
   * all terms tested with \bar{v}_h and \psi \tilde{v}_h. Initial guess: extrapolation.
   */
  double const scaling_factor_mass = this->get_scaling_factor_time_derivative_term();

  BlockVectorType solution_enriched;
  pde_operator->initialize_block_vector_velocity_pressure_enriched(solution_enriched);
  solution_enriched.block(0) = solution_np.block(0);
  solution_enriched.block(1) = velocity_enrichment_np;
  solution_enriched.block(2) = solution_np.block(1); // p^*

  // velocity-space part: \sum_i \alpha_i/\Delta t u_h^{n-i} - \sum_i \beta_i w^{n-i}
  BlockVectorType velocity_rhs, velocity_i;
  initialize_velocity_enriched(velocity_rhs);
  initialize_velocity_enriched(velocity_i);
  velocity_rhs = 0.0;
  for(unsigned int i = 0; i < solution.size(); ++i)
  {
    get_velocity_enriched(velocity_i, i);
    velocity_rhs.add(this->bdf.get_alpha(i) / this->get_time_step_size(), velocity_i);
  }

  if(this->param.convective_problem() and
     this->param.treatment_of_convective_term == TreatmentOfConvectiveTerm::Explicit)
  {
    for(unsigned int i = 0; i < convective_history.size(); ++i)
      velocity_rhs.add(-this->extra.get_beta(i), convective_history[i]);
  }

  // M (velocity-space part), block mass matrix with the current psi
  BlockVectorType rhs_velocity;
  initialize_velocity_enriched(rhs_velocity);
  pde_operator->apply_mass_operator(rhs_velocity, velocity_rhs);

  if(this->param.nonlinear_problem_has_to_be_solved())
  {
    // body force, tested with \bar{v}_h and \psi \tilde{v}_h
    if(this->param.right_hand_side)
      pde_operator->evaluate_add_body_force_term_enriched(rhs_velocity, this->get_next_time());

    auto const iter = pde_operator->solve_nonlinear_problem_enriched(solution_enriched,
                                                                     rhs_velocity,
                                                                     this->get_next_time(),
                                                                     scaling_factor_mass);

    iterations.first += 1;
    std::get<0>(iterations.second) += std::get<0>(iter);
    std::get<1>(iterations.second) += std::get<1>(iter);

    if(this->print_solver_info() and not(this->is_test))
    {
      this->pcout << std::endl << "Solve nonlinear problem (enriched):";
      print_solver_info_nonlinear(this->pcout,
                                  std::get<0>(iter),
                                  std::get<1>(iter),
                                  timer.wall_time());
    }
  }
  else // linear problem
  {
    // boundary data and body force (all rows), plus the time derivative history
    BlockVectorType rhs;
    pde_operator->initialize_block_vector_velocity_pressure_enriched(rhs);
    pde_operator->rhs_stokes_problem_enriched(rhs, this->get_next_time());
    rhs.block(0).add(1.0, rhs_velocity.block(0));
    rhs.block(1).add(1.0, rhs_velocity.block(1));

    unsigned int const n_iter =
      pde_operator->solve_linear_stokes_problem_enriched(solution_enriched,
                                                         rhs,
                                                         scaling_factor_mass);

    iterations.first += 1;
    std::get<1>(iterations.second) += n_iter;

    if(this->print_solver_info() and not(this->is_test))
    {
      this->pcout << std::endl << "Solve linear problem (enriched):";
      print_solver_info_linear(this->pcout, n_iter, timer.wall_time());
    }
  }

  solution_np.block(0)   = solution_enriched.block(0);
  velocity_enrichment_np = solution_enriched.block(1);
  solution_np.block(1)   = solution_enriched.block(2); // p^*

  /*
   * residual-based friction velocity: s (N, u_h - \hat{u}) + \nu (grad N, grad u_h) with
   *   s M \hat{u} = M (velocity-space part) + F - c(u_h) [implicit] - s_c G(p^*),
   * i.e., the momentum equation is s M (u_h - \hat{u}) + K u_h = 0 (+ boundary data)
   */
  if(this->param.wall_shear_stress_computation == WallShearStressComputation::MomentumResidual)
  {
    velocity_momentum.block(0) = solution_enriched.block(0);
    velocity_momentum.block(1) = solution_enriched.block(1);

    BlockVectorType term;
    initialize_velocity_enriched(term);

    pde_operator->apply_mass_operator(rhs_velocity, velocity_rhs);
    if(this->param.right_hand_side)
      pde_operator->evaluate_add_body_force_term_enriched(rhs_velocity, this->get_next_time());

    if(this->param.implicit_convective_problem())
    {
      pde_operator->evaluate_convective_term_enriched(term,
                                                      velocity_momentum,
                                                      this->get_next_time());
      rhs_velocity.add(-1.0, term);
    }

    pde_operator->evaluate_pressure_gradient_term_enriched(term,
                                                           solution_enriched.block(2),
                                                           this->get_next_time(),
                                                           1.0 / scaling_factor_continuity);
    rhs_velocity.add(-scaling_factor_continuity, term);

    pde_operator->apply_inverse_mass_operator(velocity_momentum_hat, rhs_velocity);
    velocity_momentum_hat *= 1.0 / scaling_factor_mass;

    mass_factor_momentum = scaling_factor_mass;
    residual_available   = true;
  }
}

template<int dim, typename Number>
void
TimeIntBDFCoupled<dim, Number>::penalty_step_enriched()
{
  dealii::Timer timer;
  timer.restart();

  /*
   * Penalty step for u_h = \bar{u}_h + \psi \tilde{u}_h: for all v_h in V_h^{enr}
   *   (v_h, u) + \Delta t (div-div and continuity penalty terms) = (v_h, u_h^{n+1}),
   * penalty parameters from the extrapolated full velocity.
   */
  BlockVectorType velocity;
  initialize_velocity_enriched(velocity);
  velocity.block(0) = solution_np.block(0);
  velocity.block(1) = velocity_enrichment_np;

  BlockVectorType rhs;
  initialize_velocity_enriched(rhs);
  pde_operator->apply_mass_operator(rhs, velocity);

  VectorType velocity_extrapolated, velocity_total_i;
  pde_operator->initialize_vector_velocity(velocity_extrapolated);
  pde_operator->initialize_vector_velocity(velocity_total_i);

  BlockVectorType velocity_i;
  initialize_velocity_enriched(velocity_i);
  for(unsigned int i = 0; i < solution.size(); ++i)
  {
    get_velocity_enriched(velocity_i, i);
    pde_operator->compute_total_velocity(velocity_total_i, velocity_i);
    velocity_extrapolated.add(this->extra.get_beta(i), velocity_total_i);
  }

  pde_operator->update_projection_operator_enriched(velocity_extrapolated,
                                                    this->get_time_step_size());

  unsigned int const n_iter = pde_operator->solve_projection_enriched(velocity, rhs);

  solution_np.block(0)   = velocity.block(0);
  velocity_enrichment_np = velocity.block(1);

  iterations_penalty.first += 1;
  iterations_penalty.second += n_iter;

  if(this->print_solver_info() and not(this->is_test))
  {
    this->pcout << std::endl << "Solve penalty step (enriched):";
    print_solver_info_linear(this->pcout, n_iter, timer.wall_time());
  }
}

template<int dim, typename Number>
void
TimeIntBDFCoupled<dim, Number>::compute_convective_history_entry(BlockVectorType &       w,
                                                                 BlockVectorType const & u,
                                                                 double const evaluation_time,
                                                                 bool const   enriched) const
{
  BlockVectorType c(w);
  if(enriched)
  {
    // c = (C_bar, C_tilde)(u_h), w = M^{-1} c with the block mass matrix
    pde_operator->evaluate_convective_term_enriched(c, u, evaluation_time);
    pde_operator->apply_inverse_mass_operator(w, c);
  }
  else
  {
    // polynomial space, U_tilde = 0
    pde_operator->evaluate_convective_term(c.block(0), u.block(0), evaluation_time);
    pde_operator->apply_inverse_mass_operator(w.block(0), c.block(0));
    w.block(1) = 0.0;
  }
}

template<int dim, typename Number>
void
TimeIntBDFCoupled<dim, Number>::penalty_step()
{
  dealii::Timer timer;
  timer.restart();

  // right-hand side term: apply mass operator
  VectorType rhs(solution_np.block(0));
  pde_operator->apply_mass_operator(rhs, solution_np.block(0));

  // extrapolate velocity to time t_n+1 and use this velocity field to
  // calculate the penalty parameter for the divergence and continuity penalty term
  VectorType velocity_extrapolated(solution_np.block(0));
  if(this->use_extrapolation)
  {
    velocity_extrapolated = 0.0;
    for(unsigned int i = 0; i < solution.size(); ++i)
      velocity_extrapolated.add(this->extra.get_beta(i), solution[i].block(0));
  }
  else
  {
    velocity_extrapolated = velocity_penalty_last_iter;
  }

  // update projection operator
  pde_operator->update_projection_operator(velocity_extrapolated, this->get_time_step_size());

  // right-hand side term: add inhomogeneous contributions of continuity penalty operator to
  // rhs-vector if desired
  if(this->param.use_continuity_penalty and this->param.continuity_penalty_use_boundary_data)
    pde_operator->rhs_add_projection_operator(rhs, this->get_next_time());

  bool const update_preconditioner =
    this->param.update_preconditioner_projection and
    ((this->time_step_number - 1) % this->param.update_preconditioner_projection_every_time_steps ==
     0);

  // solve projection step
  if(this->use_extrapolation == false)
    solution_np.block(0) = velocity_penalty_last_iter;

  unsigned int n_iter =
    pde_operator->solve_projection(solution_np.block(0), rhs, update_preconditioner);

  if(this->store_solution)
    velocity_penalty_last_iter = solution_np.block(0);

  iterations_penalty.first += 1;
  iterations_penalty.second += n_iter;

  // write output
  if(this->print_solver_info() and not(this->is_test))
  {
    this->pcout << std::endl << "Solve penalty step:";
    print_solver_info_linear(this->pcout, n_iter, timer.wall_time());
  }
}

template<int dim, typename Number>
void
TimeIntBDFCoupled<dim, Number>::postprocessing_stability_analysis()
{
  AssertThrow(this->order == 1,
              dealii::ExcMessage("Order of BDF scheme has to be 1 for this stability analysis"));

  AssertThrow(this->param.convective_problem() == false,
              dealii::ExcMessage(
                "Stability analysis can not be performed for nonlinear convective problems."));

  AssertThrow(solution[0].block(0).l2_norm() < 1.e-15 and solution[0].block(1).l2_norm() < 1.e-15,
              dealii::ExcMessage("Solution vector has to be zero for this stability analysis."));

  AssertThrow(dealii::Utilities::MPI::n_mpi_processes(this->mpi_comm) == 1,
              dealii::ExcMessage("Number of MPI processes has to be 1."));

  std::cout << std::endl << "Analysis of eigenvalue spectrum:" << std::endl;

  unsigned int const size = solution[0].block(0).locally_owned_size();

  dealii::LAPACKFullMatrix<Number> propagation_matrix(size, size);

  // loop over all columns of propagation matrix
  for(unsigned int j = 0; j < size; ++j)
  {
    // set j-th element to 1
    solution[0].block(0).local_element(j) = 1.0;

    // solve time step
    this->do_timestep_solve();

    // dst-vector velocity_np is j-th column of propagation matrix
    for(unsigned int i = 0; i < size; ++i)
    {
      propagation_matrix(i, j) = solution_np.block(0).local_element(i);
    }

    // reset j-th element to 0
    solution[0].block(0).local_element(j) = 0.0;
  }

  // compute eigenvalues
  propagation_matrix.compute_eigenvalues();

  double norm_max = 0.0;

  std::cout << "List of all eigenvalues:" << std::endl;

  for(unsigned int i = 0; i < size; ++i)
  {
    double norm = std::abs(propagation_matrix.eigenvalue(i));
    if(norm > norm_max)
      norm_max = norm;

    // print eigenvalues
    std::cout << std::scientific << std::setprecision(5) << propagation_matrix.eigenvalue(i)
              << std::endl;
  }

  std::cout << std::endl << std::endl << "Maximum eigenvalue = " << norm_max << std::endl;
}

template<int dim, typename Number>
void
TimeIntBDFCoupled<dim, Number>::prepare_vectors_for_next_timestep()
{
  Base::prepare_vectors_for_next_timestep();

  push_back(solution);
  solution[0].swap(solution_np);

  if(this->param.wall_enrichment_enabled)
  {
    push_back(velocity_enrichment);
    velocity_enrichment[0].swap(velocity_enrichment_np);

    if(this->param.convective_problem() and
       this->param.treatment_of_convective_term == TreatmentOfConvectiveTerm::Explicit)
    {
      push_back(convective_history);
      convective_history[0].swap(convective_history_np);
    }

    // U_tilde for postprocessing and the enrichment operators
    auto const & function_enrichment = pde_operator->get_function_enrichment();
    function_enrichment->enrichment_velocity = velocity_enrichment[0];
    function_enrichment->enrichment_velocity.update_ghost_values();

    // friction velocity for the next time step (psi still the one used in this time step)
    bool const residual_based_wss =
      this->param.wall_shear_stress_computation == WallShearStressComputation::MomentumResidual;

    if(residual_based_wss and residual_available)
      pde_operator->update_friction_velocity_from_residual(velocity_momentum,
                                                           velocity_momentum_hat,
                                                           mass_factor_momentum);
    else // no enriched step yet (time step 1) or gradient-based wall shear stress
      pde_operator->update_wall_enrichment_vectors(solution[0].block(0));

    residual_available = false;
  }
}

template<int dim, typename Number>
void
TimeIntBDFCoupled<dim, Number>::solve_steady_problem()
{
  this->pcout << std::endl << "Starting time loop ..." << std::endl;

  double const initial_residual = evaluate_residual();

  // pseudo-time integration in order to solve steady-state problem
  bool converged = false;

  if(this->param.convergence_criterion_steady_problem ==
     ConvergenceCriterionSteadyProblem::SolutionIncrement)
  {
    VectorType velocity_tmp;
    VectorType pressure_tmp;

    while(not(converged) and this->time < (this->end_time - this->eps) and
          this->get_time_step_number() <= this->param.max_number_of_time_steps)
    {
      // save solution from previous time step
      velocity_tmp = this->solution[0].block(0);
      pressure_tmp = this->solution[0].block(1);

      // calculate normm of solution
      double const norm_u = velocity_tmp.l2_norm();
      double const norm_p = pressure_tmp.l2_norm();
      double const norm   = std::sqrt(norm_u * norm_u + norm_p * norm_p);

      // solve time step
      this->do_timestep();

      // calculate increment:
      // increment = solution_{n+1} - solution_{n}
      //           = solution[0] - solution_tmp
      velocity_tmp *= -1.0;
      pressure_tmp *= -1.0;
      velocity_tmp.add(1.0, this->solution[0].block(0));
      pressure_tmp.add(1.0, this->solution[0].block(1));

      double const incr_u   = velocity_tmp.l2_norm();
      double const incr_p   = pressure_tmp.l2_norm();
      double const incr     = std::sqrt(incr_u * incr_u + incr_p * incr_p);
      double       incr_rel = 1.0;
      if(norm > 1.0e-10)
        incr_rel = incr / norm;

      // write output
      if(this->print_solver_info())
      {
        this->pcout << std::endl
                    << "Norm of solution increment:" << std::endl
                    << "  ||incr_abs|| = " << std::scientific << std::setprecision(10) << incr
                    << std::endl
                    << "  ||incr_rel|| = " << std::scientific << std::setprecision(10) << incr_rel
                    << std::endl;
      }

      // check convergence
      if(incr < this->param.abs_tol_steady or incr_rel < this->param.rel_tol_steady)
      {
        converged = true;
      }
    }
  }
  else if(this->param.convergence_criterion_steady_problem ==
          ConvergenceCriterionSteadyProblem::ResidualSteadyNavierStokes)
  {
    while(not(converged) and this->time < (this->end_time - this->eps) and
          this->get_time_step_number() <= this->param.max_number_of_time_steps)
    {
      this->do_timestep();

      // check convergence by evaluating the residual of
      // the steady-state incompressible Navier-Stokes equations
      double const residual = evaluate_residual();

      if(residual < this->param.abs_tol_steady or
         residual / initial_residual < this->param.rel_tol_steady)
      {
        converged = true;
      }
    }
  }
  else
  {
    AssertThrow(false, dealii::ExcMessage("not implemented."));
  }

  AssertThrow(
    converged == true,
    dealii::ExcMessage(
      "Maximum number of time steps or end time exceeded! This might be due to the fact that "
      "(i) the maximum number of time steps is simply too small to reach a steady solution, "
      "(ii) the problem is unsteady so that the applied solution approach is inappropriate, "
      "(iii) some of the solver tolerances are in conflict."));

  this->pcout << std::endl << "... done!" << std::endl;
}

template<int dim, typename Number>
double
TimeIntBDFCoupled<dim, Number>::evaluate_residual()
{
  this->pde_operator->evaluate_nonlinear_residual_steady(this->solution_np,
                                                         this->solution[0],
                                                         this->get_time());

  double residual = this->solution_np.l2_norm();

  // write output
  if(this->print_solver_info())
  {
    this->pcout << std::endl
                << "Norm of residual of steady Navier-Stokes equations:" << std::endl
                << "  ||r|| = " << std::scientific << std::setprecision(10) << residual
                << std::endl;
  }

  return residual;
}

template<int dim, typename Number>
void
TimeIntBDFCoupled<dim, Number>::print_iterations() const
{
  std::vector<std::string> names;
  std::vector<double>      iterations_avg;

  if(this->param.nonlinear_problem_has_to_be_solved())
  {
    names = {"Coupled system (nonlinear)",
             "Coupled system (linear accumulated)",
             "Coupled system (linear per nonlinear)"};

    iterations_avg.resize(3);
    iterations_avg[0] =
      (double)std::get<0>(iterations.second) / std::max(1., (double)iterations.first);
    iterations_avg[1] =
      (double)std::get<1>(iterations.second) / std::max(1., (double)iterations.first);
    if(iterations_avg[0] > std::numeric_limits<double>::min())
      iterations_avg[2] = iterations_avg[1] / iterations_avg[0];
    else
      iterations_avg[2] = iterations_avg[1];
  }
  else
  {
    names = {"Coupled system"};
    iterations_avg.resize(1);
    iterations_avg[0] =
      (double)std::get<1>(iterations.second) / std::max(1., (double)iterations.first);
  }

  if(this->param.apply_penalty_terms_in_postprocessing_step)
  {
    names.push_back("Penalty terms");
    iterations_avg.push_back(iterations_penalty.second /
                             std::max(1., (double)iterations_penalty.first));
  }

  print_list_of_iterations(this->pcout, names, iterations_avg);
}

// instantiations

template class TimeIntBDFCoupled<2, float>;
template class TimeIntBDFCoupled<2, double>;

template class TimeIntBDFCoupled<3, float>;
template class TimeIntBDFCoupled<3, double>;

} // namespace IncNS
} // namespace ExaDG
