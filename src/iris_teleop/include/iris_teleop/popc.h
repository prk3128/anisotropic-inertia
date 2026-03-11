/*********************************************************************
 Interactive Robotic Systems Lab
 Korea Advanced Institute of Science and Technology
 Prof. JeeHwan Ryu
 *********************************************************************
 \remarks		...
 \file		popc.h
 \author	Joong-Ku Lee
 \date		JAN 30, 2024
 *********************************************************************/

#ifndef POPC_H
#define POPC_H

#include "rclcpp/rclcpp.hpp"
#include "geometry_msgs/msg/pose.hpp"
#include "geometry_msgs/msg/twist.hpp"
#include "geometry_msgs/msg/wrench.hpp"
#include "geometry_msgs/msg/vector3.hpp"

#include "eigen3/Eigen/Core"
#include "eigen3/Eigen/Geometry"
#include "eigen3/Eigen/Dense"
#include <unsupported/Eigen/MatrixFunctions>

#include <iostream>
#include <math.h>
#include "iris_mathlib.h"

using namespace Eigen;
using namespace std;

#define DOF 6

typedef Matrix<double, 7, 1> Vector7d;  
typedef Matrix<double, 6, 1> Vector6d;
typedef Matrix<double, 6, 6> Matrix6d;


double InputEnergyUpdate(double previous_energy, double F, double V, double Dt)
{
  double updated_energy;
  double P;
  P = F * V;
  if (P > 0)
  {
    updated_energy = previous_energy + P * Dt;
  }
  else
  {
    updated_energy = previous_energy;
  }
  return updated_energy;
}

double OutputEnergyUpdate(double previous_energy, double F, double V, double Dt)
{
  double updated_energy;
  double P;
  P = F * V;
  if (P < 0)
  {
    updated_energy = previous_energy + P * Dt;
  }
  else
  {
    updated_energy = previous_energy;
  }
  return updated_energy;
}

class Oneport_POPC_1dof
{
  public:
  double E_in_, E_out_;

  Oneport_POPC_1dof()
  {
    E_in_ = 0.0;
    E_out_ = 0.0;
  }

  double update(const double V, const double Fe, const double Dt)
  {
    double Fe_modified = Fe;

    E_in_ = InputEnergyUpdate(E_in_, Fe, V, Dt);
    E_out_ = OutputEnergyUpdate(E_out_, Fe, V, Dt);

    if (E_out_ + E_in_ < 0.0)
    {
      if(V * V > 0.0)
      {
        double alpha = (E_out_ + E_in_)/(V*V*Dt);
        E_out_ -= Fe * V * Dt; // CONVERT TO ORIGINAL ENERGY
        Fe_modified -= alpha * V;
        E_out_ += Fe_modified * V * Dt;
      }
    }
    return Fe_modified;
  }

};

class Oneport_POPC
{
  public:
  Vector6d E_in_, E_out_;

  Oneport_POPC()
  {
    E_in_.setZero();
    E_out_.setZero();
  }

  Vector6d update(const Vector6d V, const Vector6d Fe, const double Dt)
  {
    Vector6d Fe_modified = Fe;

    for (int i{0}; i < DOF; ++i)
    {
      E_in_(i) = InputEnergyUpdate(E_in_(i), Fe(i), V(i), Dt);
      E_out_(i) = OutputEnergyUpdate(E_out_(i), Fe(i), V(i), Dt);

      if (E_out_(i) + E_in_(i) < 0.0)
      {
        if(V(i) * V(i) > 0.0)
        {
          double alpha = (E_out_(i) + E_in_(i))/(V(i)*V(i)*Dt);
          E_out_(i) -= Fe(i) * V(i) * Dt; // CONVERT TO ORIGINAL ENERGY
          Fe_modified(i) -= alpha * V(i);
          E_out_(i) += Fe_modified(i) * V(i) * Dt;
        }
      }
    }
    return Fe_modified;
  }

  Vector6d update_vel(const Vector6d V, const Vector6d Fe, const double Dt)
  {
    Vector6d V_modified = V;

    for (int i{0}; i < DOF; ++i)
    {
      E_in_(i) = InputEnergyUpdate(E_in_(i), Fe(i), V(i), Dt);
      E_out_(i) = OutputEnergyUpdate(E_out_(i), Fe(i), V(i), Dt);

      if (E_out_(i) + E_in_(i) < 0.0)
      {
        if(Fe(i) * Fe(i) > 0.0)
        {
          double beta = (E_out_(i) + E_in_(i)) / (Fe(i)*Fe(i)*Dt);
          E_out_(i) -= Fe(i) * V(i) * Dt;
          V_modified(i) -= beta * Fe(i);
          E_out_(i) += Fe(i) * V_modified(i) * Dt;
        }
      }
    }
    return V_modified;
  }

};

class POPC_Master
{
  public:
    Vector6d E_m_in_, E_m_out_, E_s_in_;

    POPC_Master()
    {
      E_m_in_.setZero();
      E_m_out_.setZero();
      E_s_in_.setZero();
    }

    Vector6d update(const Vector6d E_s_in, const Vector6d F, const Vector6d V, const double Dt, const bool only_energy_update = false)
    {
      E_s_in_ = E_s_in;
      Vector6d F_res = F;

      // ENERGY UPDATE
      for (int i{0}; i < DOF; ++i)
      {
        E_m_in_(i) = InputEnergyUpdate(E_m_in_(i), F(i), V(i), Dt);
        E_m_out_(i) = OutputEnergyUpdate(E_m_out_(i), F(i), V(i), Dt);

        if (!only_energy_update)
        {
          if (E_m_out_(i) + E_s_in_(i) < 0.0)
          {

            if(V(i) * V(i) > 0.0)
            {
              double alpha = (E_m_out_(i) + E_s_in_(i))/(V(i)*V(i)*Dt);
              E_m_out_(i) -= F(i) * V(i) * Dt; // CONVERT TO ORIGINAL ENERGY
              F_res(i) -= alpha * V(i);
              E_m_out_(i) += F_res(i) * V(i) * Dt;
            }
          }
        }
      }
      // F_res *= -1.0;
      return F_res;
    }

    Vector6d update_v2(const Vector6d E_s_in, const Vector6d F_energymeasure, const Vector6d V_energymeasure, const Vector6d F_tomodify, const double Dt, const bool only_energy_update = false)
    {
      E_s_in_ = E_s_in;
      Vector6d F_res = F_tomodify;

      // ENERGY UPDATE
      for (int i{0}; i < DOF; ++i)
      {
        E_m_in_(i) = InputEnergyUpdate(E_m_in_(i), F_energymeasure(i), V_energymeasure(i), Dt);
        E_m_out_(i) = OutputEnergyUpdate(E_m_out_(i), F_energymeasure(i), V_energymeasure(i), Dt);

        if (!only_energy_update)
        {
          if (E_m_out_(i) + E_s_in_(i) < 0.0)
          {
            if (V_energymeasure(i) * V_energymeasure(i) > 0.0)
            {
              double alpha = (E_m_out_(i) + E_s_in_(i)) / (V_energymeasure(i) * V_energymeasure(i) * Dt);
              F_res(i) -= alpha * V_energymeasure(i);
              E_m_out_(i) -= alpha * V_energymeasure(i) * V_energymeasure(i) * Dt; 
            }
          }
        }
      }
      return F_res;
    }
};

class POPC_Slave
{
  public:
    Vector6d E_s_in_, E_s_out_, E_m_in_;

    POPC_Slave()
    {
      E_s_in_.setZero();
      E_s_out_.setZero();
      E_m_in_.setZero();
    }

    Vector6d update(const Vector6d E_m_in, const Vector6d F, const Vector6d V, const double Dt, const bool only_energy_update = false)
    {
      E_m_in_ = E_m_in;
      Vector6d V_res = V;

      // ENERGY UPDATE
      for (int i{0}; i < DOF; ++i)
      {
        E_s_in_(i) = InputEnergyUpdate(E_s_in_(i), F(i), V(i), Dt);
        E_s_out_(i) = OutputEnergyUpdate(E_s_out_(i), F(i), V(i), Dt);

        if (!only_energy_update)
        {
          if (E_s_out_(i) + E_m_in_(i) < 0.0)
          {
            if (F(i) * F(i) > 0.0)
            {
              double beta = (E_s_out_(i) + E_m_in_(i)) / (F(i)*F(i)*Dt);
              E_s_out_(i) -= F(i) * V(i) * Dt;
              V_res(i) -= beta * F(i);
              E_s_out_(i) += F(i) * V_res(i) * Dt;
            }
          }
        }
      }
      return V_res;
    }

    Vector6d update_v2(const Vector6d E_m_in, const Vector6d F_energymeasure, const Vector6d V_energymeasure, const Vector6d V_tomodify, const double Dt, const bool only_energy_update = false)
    {
      E_m_in_ = E_m_in;
      Vector6d V_res = V_tomodify;

      // ENERGY UPDATE
      for (int i{0}; i < DOF; ++i)
      {
        E_s_in_(i) = InputEnergyUpdate(E_s_in_(i), F_energymeasure(i), V_energymeasure(i), Dt);
        E_s_out_(i) = OutputEnergyUpdate(E_s_out_(i), F_energymeasure(i), V_energymeasure(i), Dt);

        if (!only_energy_update)
        {
          if (E_s_out_(i) + E_m_in_(i) < 0.0)
          {
            if (F_energymeasure(i) * F_energymeasure(i) > 0.0)
            {
              double beta = (E_s_out_(i) + E_m_in_(i)) / (F_energymeasure(i) * F_energymeasure(i) * Dt);
              V_res(i) -= beta * F_energymeasure(i);
              E_s_out_(i) -= beta * F_energymeasure(i) * F_energymeasure(i) * Dt;
            }
          }
        }
      }
      return V_res;
    }
};

class POPC_MasterOnly
{
  public:
    Vector6d E_m_in_, E_m_out_, E_s_in_, E_s_out_;

    POPC_MasterOnly()
    {
      E_m_in_.setZero();
      E_m_out_.setZero();
      E_s_in_.setZero();
      E_s_out_.setZero();
    }

    Vector6d update_master(const Vector6d F, const Vector6d V, const Vector6d Fe, const double Dt, const bool only_energy_update = false)
    {
      Vector6d V_res = V;
      // ENERGY UPDATE
      for (int i{0}; i < DOF; ++i)
      {

        if (abs(Fe(i)) > 3.0)
        {
          E_m_in_(i) = InputEnergyUpdate(E_m_in_(i), F(i), V(i), Dt);
          E_m_out_(i) = OutputEnergyUpdate(E_m_out_(i), F(i), V(i), Dt);

          if (!only_energy_update)
          {
            if (E_m_out_(i) + E_s_in_(i) < 0.0)
            {

              if(F(i) * F(i) > 0.0)
              {
                double beta = (E_m_out_(i) + E_s_in_(i))/(F(i)*F(i)*Dt);
                E_m_out_(i) -= F(i) * V(i) * Dt; // CONVERT TO ORIGINAL ENERGY
                V_res(i) -= beta * F(i);
                E_m_out_(i) += F(i) * V_res(i) * Dt;
              }
            }
          }
        }
        
      }
      return V_res;
    }

    Vector6d update_slave(const Vector6d F, const Vector6d V, const double Dt, const bool only_energy_update = false)
    {
      Vector6d F_res = F;

      // ENERGY UPDATE
      for (int i{0}; i < DOF; ++i)
      {
        E_s_in_(i) = InputEnergyUpdate(E_s_in_(i), F(i), V(i), Dt);
        E_s_out_(i) = OutputEnergyUpdate(E_s_out_(i), F(i), V(i), Dt);

        if (!only_energy_update)
        {
          if (E_s_out_(i) + E_m_in_(i) < 0.0)
          {
            if (V(i) * V(i) > 0.0)
            {
              double alpha = (E_s_out_(i) + E_m_in_(i)) / (V(i)*V(i)*Dt);
              E_s_out_(i) -= F(i) * V(i) * Dt;
              F_res(i) -= alpha * V(i);
              E_s_out_(i) += F_res(i) * V(i) * Dt;
            }
          }
        }
      }
      return F_res;
    }

    Vector6d update_slave_damping(const Vector6d F, const Vector6d V, const double Dt)
    {
      Vector6d damping_desired = Vector6d::Zero();

      for (int i{0}; i < DOF; ++i)
      {
        E_s_in_(i) = InputEnergyUpdate(E_s_in_(i), F(i), V(i), Dt);
        E_s_out_(i) = OutputEnergyUpdate(E_s_out_(i), F(i), V(i), Dt);

        if (E_s_out_(i) + E_s_in_(i) < 0.0)
        {
          if(V(i) * V(i) > 0.0)
          {
            double alpha = (E_s_out_(i) + E_s_in_(i))/(V(i)*V(i)*Dt);
            E_s_out_(i) -= alpha * V(i) * V(i) * Dt;
            damping_desired(i) = alpha; 


            // E_out_(i) -= Fe(i) * V(i) * Dt; // CONVERT TO ORIGINAL ENERGY
            // Fe_modified(i) -= alpha * V(i);
            // E_out_(i) += Fe_modified(i) * V(i) * Dt;
            // damping_desired(i) = alpha;
          }
        }
      }
      return damping_desired;
    }
};

class POPC_Human
{
public:
  Vector6d E_m_in_, E_m_out_;

  POPC_Human()
  {
    E_m_in_.setZero();
    E_m_out_.setZero();
  }

  void update(const Vector6d Fh, const Vector6d Vm, const double Dt)
  {
    // ENERGY UPDATE
      for (int i{0}; i < DOF; ++i)
      {
        E_m_in_(i) = InputEnergyUpdate(E_m_in_(i), Fh(i), Vm(i), Dt);
        E_m_out_(i) = OutputEnergyUpdate(E_m_out_(i), Fh(i), Vm(i), Dt);
      }
  }
};

class POPC_Robot
{
public: 
  Vector6d E_s_in_, E_s_out_, E_m_out_;

  POPC_Robot()
  {
    E_s_in_.setZero();
    E_s_out_.setZero();
    E_m_out_.setZero();
  }

  Vector6d update(const Vector6d E_m_out, const Vector6d Fe, const Vector6d Vs, const double Dt)
  {
    E_m_out_ = E_m_out;
    Vector6d Fe_res = Fe;

    // ENERGY UPDATE
    for (int i{0}; i < DOF; ++i)
    {
      E_s_in_(i) = InputEnergyUpdate(E_s_in_(i), Fe(i), Vs(i), Dt);
      E_s_out_(i) = OutputEnergyUpdate(E_s_out_(i), Fe(i), Vs(i), Dt);

      if (E_s_out_(i) - E_s_in_(i) < 0.0)
      {
        if (Vs(i) * Vs(i) > 0.0)
        {
          double alpha = (E_s_out_(i) - E_s_in_(i))/(Vs(i)*Vs(i)*Dt);
          E_s_out_(i) -= Fe(i) * Vs(i) * Dt;
          Fe_res(i) -= alpha * Vs(i);
          E_s_out_(i) += Fe_res(i) * Vs(i) * Dt;
        }
      }
    }
    return Fe_res;
  }
};

class POPC_Desireddamping
{
  public:
  Vector6d E_in_, E_out_;

  POPC_Desireddamping()
  {
    E_in_.setZero();
    E_out_.setZero();
  }

  Vector6d update(const Vector6d V, const Vector6d Fe, const double Dt)
  {
    // Vector6d Fe_modified = Fe;

    // for (int i{0}; i < DOF; ++i)
    // {
    //   E_in_(i) = InputEnergyUpdate(E_in_(i), Fe(i), V(i), Dt);
    //   E_out_(i) = OutputEnergyUpdate(E_out_(i), Fe(i), V(i), Dt);

    //   if (E_out_(i) + E_in_(i) < 0.0)
    //   {
    //     if(V(i) * V(i) > 0.0)
    //     {
    //       double alpha = (E_out_(i) + E_in_(i))/(V(i)*V(i)*Dt);
    //       E_out_(i) -= Fe(i) * V(i) * Dt; // CONVERT TO ORIGINAL ENERGY
    //       Fe_modified(i) -= alpha * V(i);
    //       E_out_(i) += Fe_modified(i) * V(i) * Dt;
    //     }
    //   }
    // }
    // return Fe_modified;

    Vector6d Fe_modified = Fe;
    Vector6d damping_desired = Vector6d::Zero();

    for (int i{0}; i < DOF; ++i)
    {
      E_in_(i) = InputEnergyUpdate(E_in_(i), Fe(i), V(i), Dt);
      E_out_(i) = OutputEnergyUpdate(E_out_(i), Fe(i), V(i), Dt);

      if (E_out_(i) + E_in_(i) < 0.0)
      {
        if(V(i) * V(i) > 0.0)
        {
          double alpha = (E_out_(i) + E_in_(i))/(V(i)*V(i)*Dt);
          E_out_(i) -= alpha * V(i) * V(i) * Dt;
          damping_desired(i) = alpha; 


          // E_out_(i) -= Fe(i) * V(i) * Dt; // CONVERT TO ORIGINAL ENERGY
          // Fe_modified(i) -= alpha * V(i);
          // E_out_(i) += Fe_modified(i) * V(i) * Dt;
          // damping_desired(i) = alpha;
        }
      }
    }

    return damping_desired;
  } 
};



#endif





















