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

#ifndef INCLUDE_EXADG_INCOMPRESSIBLE_FLOW_WITH_TRANSPORT_USER_INTERFACE_APPLICATION_BASE_H_
#define INCLUDE_EXADG_INCOMPRESSIBLE_FLOW_WITH_TRANSPORT_USER_INTERFACE_APPLICATION_BASE_H_

// deal.II
#include <deal.II/base/timer.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/manifold_lib.h>
#include <deal.II/grid/tria_description.h>

// ExaDG
#include <exadg/grid/grid.h>
#include <exadg/grid/grid_utilities.h>

#include <exadg/incompressible_navier_stokes/postprocessor/postprocessor.h>
#include <exadg/incompressible_navier_stokes/user_interface/boundary_descriptor.h>
#include <exadg/incompressible_navier_stokes/user_interface/field_functions.h>
#include <exadg/incompressible_navier_stokes/user_interface/parameters.h>

#include <exadg/convection_diffusion/postprocessor/postprocessor.h>
#include <exadg/convection_diffusion/user_interface/boundary_descriptor.h>
#include <exadg/convection_diffusion/user_interface/field_functions.h>
#include <exadg/convection_diffusion/user_interface/parameters.h>
#include <exadg/rans_transport_equations/postprocessor/postprocessor.h>
#include <exadg/rans_transport_equations/user_interface/parameters.h>
#include <exadg/rans_transport_equations/user_interface/boundary_descriptor.h>

#include <exadg/operators/resolution_parameters.h>
#include <exadg/postprocessor/output_parameters.h>

namespace ExaDG
{
namespace FTI
{
template<int dim, typename Number>
class FluidBase
{
public:
  virtual void
  add_parameters(dealii::ParameterHandler & prm, std::vector<std::string> const & subsection_names)
  {
    for(auto & name : subsection_names)
    {
      prm.enter_subsection(name);
    }

    resolution.add_parameters(prm);

    output_parameters.add_parameters(prm);

    for(auto & name : subsection_names)
    {
      (void)name;
      prm.leave_subsection();
    }
  }

  FluidBase(std::string parameter_file, MPI_Comm const & comm)
    : mpi_comm(comm),
      pcout(std::cout, dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0),
      parameter_file(parameter_file)
  {
  }

  virtual ~FluidBase()
  {
  }

  virtual void
  setup(std::shared_ptr<Grid<dim>> &                      grid,
        std::shared_ptr<dealii::Mapping<dim>> &           mapping,
        std::shared_ptr<MultigridMappings<dim, Number>> & multigrid_mappings,
        std::vector<std::string> const &                  subsection_names)
  {
    parse_parameters(subsection_names);

    // set resolution parameters
    param.degree_u             = resolution.degree;
    param.grid.n_refine_global = resolution.refine_space;

    set_parameters();
    param.check(pcout);

    dealii::Timer timer_print;
    timer_print.restart();

    param.print(pcout, "List of parameters:");

    parameter_print_wall_time = timer_print.wall_time();

    // grid
    grid = std::make_shared<Grid<dim>>();
    create_grid(*grid, mapping, multigrid_mappings);
    print_grid_info(pcout, *grid);

    // boundary conditions
    boundary_descriptor = std::make_shared<IncNS::BoundaryDescriptor<dim>>();
    set_boundary_descriptor();
    verify_boundary_conditions<dim>(*boundary_descriptor, *grid);

    // field functions
    field_functions = std::make_shared<IncNS::FieldFunctions<dim>>();
    set_field_functions();
  }

  virtual std::shared_ptr<IncNS::PostProcessorBase<dim, Number>>
  create_postprocessor() = 0;

  IncNS::Parameters const &
  get_parameters() const
  {
    return param;
  }

  std::shared_ptr<IncNS::BoundaryDescriptor<dim> const>
  get_boundary_descriptor() const
  {
    return boundary_descriptor;
  }

  std::shared_ptr<IncNS::FieldFunctions<dim> const>
  get_field_functions() const
  {
    return field_functions;
  }

  double 
  get_parameter_print_wall_time() const
  {
    return parameter_print_wall_time;
  }

  // Analytical mesh motion
  virtual std::shared_ptr<dealii::Function<dim>>
  create_mesh_movement_function()
  {
    std::shared_ptr<dealii::Function<dim>> mesh_motion =
      std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim);

    return mesh_motion;
  }

protected:
  virtual void
  parse_parameters(std::vector<std::string> const & subsection_names)
  {
    dealii::ParameterHandler prm;
    this->add_parameters(prm, subsection_names);
    prm.parse_input(parameter_file, "", true, true);
  }

  MPI_Comm const mpi_comm;

  dealii::ConditionalOStream pcout;

  IncNS::Parameters param;

  std::shared_ptr<IncNS::FieldFunctions<dim>>     field_functions;
  std::shared_ptr<IncNS::BoundaryDescriptor<dim>> boundary_descriptor;

  std::string parameter_file;

  OutputParameters output_parameters;

  double parameter_print_wall_time = 0.0;

private:
  virtual void
  set_parameters() = 0;

  virtual void
  create_grid(Grid<dim> &                                       grid,
              std::shared_ptr<dealii::Mapping<dim>> &           mapping,
              std::shared_ptr<MultigridMappings<dim, Number>> & multigrid_mappings) = 0;

  virtual void
  set_boundary_descriptor() = 0;

  virtual void
  set_field_functions() = 0;

  SpatialResolutionParameters resolution;
};

template<int dim, typename Number>
class ScalarBase
{
public:
  virtual void
  add_parameters(dealii::ParameterHandler & prm, std::vector<std::string> const & subsection_names)
  {
    for(auto & name : subsection_names)
    {
      prm.enter_subsection(name);
    }

    prm.enter_subsection("SpatialResolution");
    {
      prm.add_parameter("Degree",
                        degree,
                        "Polynomial degree of shape functions.",
                        dealii::Patterns::Integer(1),
                        true);
    }
    prm.leave_subsection();

    output_parameters.add_parameters(prm);

    for(auto & name : subsection_names)
    {
      (void)name;
      prm.leave_subsection();
    }
  }

  ScalarBase(std::string parameter_file, MPI_Comm const & comm)
    : mpi_comm(comm),
      pcout(std::cout, dealii::Utilities::MPI::this_mpi_process(comm) == 0),
      parameter_file(parameter_file),
      degree(1)
  {
  }

  virtual ~ScalarBase()
  {
  }

  void
  setup(std::vector<std::string> const & subsection_names, Grid<dim> const & grid)
  {
    parse_parameters(subsection_names);

    // ScalarBase: param, RANSBase: its RANS::Parameters (check() and print() are virtual)
    ConvDiff::Parameters & parameters = get_writable_parameters();

    // set degree of shape functions (note that the refinement level is identical to fluid domain)
    parameters.degree = degree;

    set_parameters();
    parameters.check();

    dealii::Timer timer_print;
    timer_print.start();

    parameters.print(this->pcout,
                     "List of parameters for quantity " + subsection_names.back() + ":");

    parameter_print_wall_time = timer_print.wall_time();

    // boundary conditions
    create_boundary_descriptor();
    set_boundary_descriptor();
    verify_boundary_descriptor(grid);

    // field functions
    field_functions = std::make_shared<ConvDiff::FieldFunctions<dim>>();
    set_field_functions();
  }

  virtual std::shared_ptr<ConvDiff::PostProcessorBase<dim, Number>>
  create_postprocessor() = 0;

  virtual ConvDiff::Parameters const &
  get_parameters() const
  {
    return param;
  }

  virtual std::shared_ptr<ConvDiff::BoundaryDescriptor<dim> const>
  get_boundary_descriptor() const
  {
    return boundary_descriptor;
  }

  std::shared_ptr<ConvDiff::FieldFunctions<dim> const>
  get_field_functions() const
  {
    return field_functions;
  }

  double 
  get_parameter_print_wall_time() const
  {
    return parameter_print_wall_time;
  }

protected:
  virtual void
  parse_parameters(std::vector<std::string> const & subsection_names)
  {
    dealii::ParameterHandler prm;
    this->add_parameters(prm, subsection_names);
    prm.parse_input(parameter_file, "", true, true);
  }

  // the parameters that setup() fills (RANSBase: its RANS::Parameters)
  virtual ConvDiff::Parameters &
  get_writable_parameters()
  {
    return param;
  }

  virtual void
  create_boundary_descriptor()
  {
    boundary_descriptor = std::make_shared<ConvDiff::BoundaryDescriptor<dim>>();
  }

  virtual void
  verify_boundary_descriptor(Grid<dim> const & grid)
  {
    verify_boundary_conditions(*boundary_descriptor, grid);
  }

  MPI_Comm const mpi_comm;

  dealii::ConditionalOStream pcout;

  ConvDiff::Parameters                               param;
  std::shared_ptr<ConvDiff::FieldFunctions<dim>>     field_functions;
  std::shared_ptr<ConvDiff::BoundaryDescriptor<dim>> boundary_descriptor;

  std::string parameter_file;

  OutputParameters output_parameters;

  double parameter_print_wall_time = 0.0;

private:
  virtual void
  set_parameters() = 0;

  virtual void
  set_boundary_descriptor() = 0;

  virtual void
  set_field_functions() = 0;

  unsigned int degree;
};

/*
 * RANS transport equations (turbulence model, e.g. k and omega) of the coupled problem: one
 * operator with one block per RANS variable, like a scalar, but a separate object of the
 * application (ApplicationBase::rans) with the input subsection "RANS" and the RANS parameters.
 */
template<int dim, typename Number>
class RANSBase : public ScalarBase<dim, Number>
{
public:
  RANSBase(std::string parameter_file, MPI_Comm const & comm)
    : ScalarBase<dim, Number>(parameter_file, comm)
  {
  }

  RANS::Parameters const &
  get_parameters() const override
  {
    return param;
  }


  // RANS boundary conditions (with CellDirichlet)
  std::shared_ptr<RANS::BoundaryDescriptor<dim> const>
  get_rans_boundary_descriptor() const
  {
    return boundary_descriptor;
  }

  // ConvDiff part: CellDirichlet as Neumann with h = 0
  std::shared_ptr<ConvDiff::BoundaryDescriptor<dim> const>
  get_boundary_descriptor() const override
  {
    return conv_diff_boundary_descriptor;
  }

protected:
  ConvDiff::Parameters &
  get_writable_parameters() override
  {
    return param;
  }

  void
  create_boundary_descriptor() override
  {
    boundary_descriptor = std::make_shared<RANS::BoundaryDescriptor<dim>>();
  }

  void
  verify_boundary_descriptor(Grid<dim> const & grid) override
  {
    conv_diff_boundary_descriptor = boundary_descriptor->get_conv_diff_boundary_descriptor();
    verify_boundary_conditions(*conv_diff_boundary_descriptor, grid);
  }

  // RANS parameters and boundary conditions; the same names as in ScalarBase (hidden here, not
  // used for RANS), so that the applications set this->param.turbulence_model_data and
  // this->boundary_descriptor->cell_dirichlet_bc etc. unchanged
  RANS::Parameters                               param;
  std::shared_ptr<RANS::BoundaryDescriptor<dim>> boundary_descriptor;

  // ConvDiff part of the boundary conditions (after set_boundary_descriptor())
  std::shared_ptr<ConvDiff::BoundaryDescriptor<dim>> conv_diff_boundary_descriptor;
};

template<int dim, typename Number>
class ApplicationBase
{
public:
  void
  add_parameters(dealii::ParameterHandler & prm)
  {
    AssertThrow(fluid.get(), dealii::ExcMessage("fluid has not been initialized."));

    fluid->add_parameters(prm, {"Fluid"});

    for(unsigned int i = 0; i < scalars.size(); ++i)
    {
      AssertThrow(scalars[i].get(),
                  dealii::ExcMessage("scalar[" + std::to_string(i) +
                                     "] has not been initialized."));

      scalars[i]->add_parameters(prm, {"Scalar" + std::to_string(i)});
    }
    if(rans)
      rans->add_parameters(prm, {"RANS"});
  }

  ApplicationBase(std::string parameter_file, MPI_Comm const & comm)
    : mpi_comm(comm),
      pcout(std::cout, dealii::Utilities::MPI::this_mpi_process(comm) == 0),
      parameter_file(parameter_file)
  {
  }

  virtual ~ApplicationBase()
  {
  }

  void
  setup(std::shared_ptr<Grid<dim>> &                      grid,
        std::shared_ptr<dealii::Mapping<dim>> &           mapping,
        std::shared_ptr<MultigridMappings<dim, Number>> & multigrid_mappings)
  {
    AssertThrow(fluid.get(), dealii::ExcMessage("fluid has not been initialized."));

    // The fluid field is defined as the field that creates the grid and the mapping, while all
    // scalar fields use the same grid/mapping
    fluid->setup(grid, mapping, multigrid_mappings, {"Fluid"});

    for(unsigned int i = 0; i < scalars.size(); ++i)
    {
      AssertThrow(scalars[i].get(),
                  dealii::ExcMessage("scalar[" + std::to_string(i) +
                                     "] has not been initialized."));

      scalars[i]->setup({"Scalar" + std::to_string(i)}, *grid);

      // do additional parameter checks
      AssertThrow(scalars[i]->get_parameters().ale_formulation ==
                    fluid->get_parameters().ale_formulation,
                  dealii::ExcMessage(
                    "Parameter ale_formulation is different for fluid field and scalar field"));

      AssertThrow(
        scalars[i]->get_parameters().adaptive_time_stepping ==
          fluid->get_parameters().adaptive_time_stepping,
        dealii::ExcMessage(
          "The option adaptive_time_stepping has to be consistent for fluid and scalar transport solvers."));
    }
    // RANS transport equations: after the scalars (the scalars, e.g. the temperature, are solved
    // first in every time step)
    if(rans)
    {
      rans->setup({"RANS"}, *grid);

      AssertThrow(rans->get_parameters().turbulence_model_data.is_active,
                  dealii::ExcMessage("RANS: the turbulence model is not active."));

      AssertThrow(rans->get_parameters().ale_formulation == fluid->get_parameters().ale_formulation,
                  dealii::ExcMessage(
                    "Parameter ale_formulation is different for fluid field and RANS field"));

      AssertThrow(
        rans->get_parameters().adaptive_time_stepping ==
          fluid->get_parameters().adaptive_time_stepping,
        dealii::ExcMessage(
          "The option adaptive_time_stepping has to be consistent for fluid and RANS solvers."));
    }
  }

  std::shared_ptr<FluidBase<dim, Number>>               fluid;
  std::vector<std::shared_ptr<ScalarBase<dim, Number>>> scalars;

  std::shared_ptr<RANSBase<dim, Number>> rans;

protected:
  MPI_Comm const mpi_comm;

  dealii::ConditionalOStream pcout;

private:
  std::string parameter_file;
};

} // namespace FTI
} // namespace ExaDG


#endif /* INCLUDE_EXADG_INCOMPRESSIBLE_FLOW_WITH_TRANSPORT_USER_INTERFACE_APPLICATION_BASE_H_ */
