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

#ifndef INCLUDE_EXADG_RANS_TRANSPORT_EQUATIONS_USER_INTERFACE_ENUM_TYPES_H_
#define INCLUDE_EXADG_RANS_TRANSPORT_EQUATIONS_USER_INTERFACE_ENUM_TYPES_H_

namespace ExaDG
{
namespace RANS
{
/*
 *  Treatment of the terms of the RANS transport equations in the BDF time step: Explicit (at the
 *  previous time step) or Implicit (linearized, Newton_Explicit / Newton_Implicit parts).
 */
enum class TreatmentOfVariableViscosity
{
  Undefined,
  Explicit,
  Implicit
};

enum class TreatmentOfProduction
{
  Undefined,
  Explicit,
  Implicit
};

enum class TreatmentOfSquareGradient
{
  Undefined,
  Explicit,
  Implicit
};

enum class TreatmentOfDissipation
{
  Undefined,
  Explicit,
  Implicit
};

enum class TreatmentOfCrossDiffusion
{
  Undefined,
  Explicit,
  Implicit
};

/*
 * Solution of the nonlinear system of the implicit BDF time step:
 *
 *   LinearlyImplicit: one linear solve per time step, linearized at the previous time step
 *   Newton:           Newton iteration for the increment (Bassi et al. 2014, Eqs. 42-43)
 */
enum class NonlinearSolver
{
  Undefined,
  LinearlyImplicit,
  Newton
};

} // namespace RANS

// transitional (RANS refactor, removed in R9): old names of the enums for the applications
namespace ConvDiff
{
using RANS::NonlinearSolver;
using RANS::TreatmentOfCrossDiffusion;
using RANS::TreatmentOfDissipation;
using RANS::TreatmentOfProduction;
using RANS::TreatmentOfSquareGradient;
using RANS::TreatmentOfVariableViscosity;
} // namespace ConvDiff
} // namespace ExaDG

#endif /* INCLUDE_EXADG_RANS_TRANSPORT_EQUATIONS_USER_INTERFACE_ENUM_TYPES_H_ */
