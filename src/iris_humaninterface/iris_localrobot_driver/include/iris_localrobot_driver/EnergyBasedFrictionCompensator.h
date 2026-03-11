/*********************************************************************
 Interactive Robotic Systems Lab
 Korea Advanced Institute of Science and Technology
 Prof. JeeHwan Ryu
 *********************************************************************
 \remarks		...
 \file		IRiS_EnergyBasedFrictionCompensator.h
 \author	Joong-Ku Lee
 \date		NOV 2, 2022
 *********************************************************************/


/**********************************************************************
 * Special NOTE:
 * THIS ALGORITHM IS UNDER PUBLICATION PROCESS.
 * CONTACT JOONG-KU, LEE (iamjoong9@kaist.ac.kr) FOR ANY FURTHER DETAIL
***********************************************************************/

#ifndef IRIS_ENERGYBASEDFRICTIONCOMPENSATOR_H
#define IRIS_ENERGYBASEDFRICTIONCOMPENSATOR_H

#include <Eigen/Dense>
#include <thread>
#include <Eigen/QR>    
#include <deque>


#define GD_ITERATION 20000
#define LEARNING_RATE 0.005

using namespace Eigen;
using namespace std;

typedef Eigen::Matrix<double,7,1> Vector7d; 


class EBFC_Coulomb
{
public:
    void putVelocityandTorque(const double &velocity, const double &torque, const double &velocity_filtered,  const double &dt)
    {
        Velocity = velocity;
        Torque = torque;
        Velocity_filtered = velocity_filtered;
        Energy += torque * velocity * dt;
        signvdotv += abs(velocity) * dt;
    }

    bool detectCycle()
    {
        if ((!vel_lower_threshold_reached) && (abs(Velocity_filtered) > vel_upper_threshold))
        {
            vel_upper_threshold_reached = true;
        }
        if ((vel_upper_threshold_reached) && (abs(Velocity_filtered) < vel_lower_threshold))
        {
            vel_lower_threshold_reached = true;
        }
        if ((vel_upper_threshold_reached) && (vel_lower_threshold_reached))
        {
            friction_coeff_update_required = true;
            vel_upper_threshold_reached = false;
            vel_lower_threshold_reached = false;
        }
        return friction_coeff_update_required;
    }

    void calculateFrictionCoeff()
    {
        double coulomb_increment = (Energy - Energy_cyclic) / signvdotv;
        CoulombFrictionCoeff += coulomb_increment;

        Energy_cyclic = Energy;
        signvdotv = 0.0;
        friction_coeff_update_required = false;
    }

    void run(const double &velocity, const double &torque, const double &velocity_filtered, const double &dt)
    {
        putVelocityandTorque(velocity, torque, velocity_filtered, dt);
        if(detectCycle())
        {
            calculateFrictionCoeff();
        }
    }

    double getCoulombFrictionCoeff()
    {
        return CoulombFrictionCoeff;
    }

    double getEnergy()
    {
        return Energy;
    }

    double getEnergyCyclic()
    {
        return Energy_cyclic;
    }

private:
    double Velocity{0.0}, Torque{0.0}, Velocity_filtered{0.0}, Energy{0.0}, Energy_cyclic{0.0}, signvdotv{0.0}, CoulombFrictionCoeff{0.0};
    bool vel_upper_threshold_reached{false}, vel_lower_threshold_reached{false}, friction_coeff_update_required{false};
    const double vel_upper_threshold{0.2}, vel_lower_threshold{0.05};

};

class EBFC_Viscous
{
public:
    void putVelocityandTorque(const double &velocity, const double &torque, const double &velocity_filtered, const double &dt)
    {
        Velocity = velocity;
        Torque = torque;
        Velocity_filtered = velocity_filtered;
        Energy += torque * velocity * dt;
        v_square_dt += velocity * velocity * dt;
    }

    bool detectCycle()
    {
        if ((!vel_lower_threshold_reached) && (abs(Velocity_filtered) > vel_upper_threshold))
        {
            vel_upper_threshold_reached = true;
        }
        if ((vel_upper_threshold_reached) && (abs(Velocity_filtered) < vel_lower_threshold))
        {
            vel_lower_threshold_reached = true;
        }
        if ((vel_upper_threshold_reached) && (vel_lower_threshold_reached))
        {
            friction_coeff_update_required = true;
            vel_upper_threshold_reached = false;
            vel_lower_threshold_reached = false;
        }
        return friction_coeff_update_required;
    }

    void calculateFrictionCoeff()
    {
        double viscous_increment = (Energy - Energy_cyclic) / v_square_dt;
        ViscousFrictionCoeff += viscous_increment;

        Energy_cyclic = Energy;
        v_square_dt = 0.0;
        friction_coeff_update_required = false;
    }

    void run(const double &velocity, const double &torque, const double &velocity_filtered, const double &dt)
    {
        putVelocityandTorque(velocity, torque, velocity_filtered, dt);
        if(detectCycle())
        {
            calculateFrictionCoeff();
        }
    }

    double getViscousFrictionCoeff()
    {
        return ViscousFrictionCoeff;
    }

    double getEnergy()
    {
        return Energy;
    }

    double getEnergyCyclic()
    {
        return Energy_cyclic;
    }

private:
    double Velocity{0.0}, Torque{0.0}, Velocity_filtered{0.0}, Energy{0.0}, Energy_cyclic{0.0}, v_square_dt{0.0}, ViscousFrictionCoeff{0.0};
    bool vel_upper_threshold_reached{false}, vel_lower_threshold_reached{false}, friction_coeff_update_required{false};
    const double vel_upper_threshold{0.2}, vel_lower_threshold{0.05};

};

class EBFC_Mixed
{
public:
    void putVelocityandTorque(const double &velocity, const double &torque, const double &velocity_filtered, const double &dt)
    {
        Velocity = velocity;
        Torque = torque;
        Velocity_filtered = velocity_filtered;
        Energy += torque * velocity * dt;
        signvdotv += abs(velocity) * dt;
        v_square_dt += velocity * velocity * dt;

        velocity_stack.push_back(velocity);
        dt_stack.push_back(dt);
    }

    bool detectCycle()
    {
        if ((!vel_lower_threshold_reached) && (abs(Velocity_filtered) > vel_upper_threshold))
        {
            vel_upper_threshold_reached = true;
        }
        if ((vel_upper_threshold_reached) && (abs(Velocity_filtered) < vel_lower_threshold))
        {
            vel_lower_threshold_reached = true;
        }
        if ((vel_upper_threshold_reached) && (vel_lower_threshold_reached))
        {
            friction_coeff_update_required = true;
            vel_upper_threshold_reached = false;
            vel_lower_threshold_reached = false;
        }
        return friction_coeff_update_required;
    }

    void calculateFrictionCoeff()
    {
        double Energy_gap = Energy - Energy_cyclic;

        // PARAMETER - WINDOWSIZE: ESTIMATES FRICTION COEF. BASED ON THIS NUMBER OF DATA
        int windowsize = 10;

        // IF calculateFrictionCoeff() CALLED, LOG THIS CYCLE'S ENERGY, |V|*DT,  V^2*DT.
        Energy_gap_log.push_back(Energy_gap);
        signvdotv_log.push_back(signvdotv);
        v_square_dt_log.push_back(v_square_dt);

        // CAN ESTIMATE FRICTION COEF. ONLY WHEN THERE'S TWO OR MORE LOGS.
        if (Energy_gap_log.size() >= 2)
        {
            // BASIC EQUATION: E = [Vc, Vv] * Mu
            // WE HAVE E - Energy_gap_log
            //         Vc - signvdotv_log
            //         Vv - v_square_dt_log
            // WITH THIS INFORMATION, WE WILL INVERSELY ESTIMATE Mu, THROUGH PSEUDO INVERSE.

            Eigen::VectorXd E = Eigen::Map<Eigen::VectorXd, Eigen::Unaligned>(Energy_gap_log.data(), Energy_gap_log.size());
            Eigen::VectorXd Vc = Eigen::Map<Eigen::VectorXd, Eigen::Unaligned>(signvdotv_log.data(), signvdotv_log.size());
            Eigen::VectorXd Vv = Eigen::Map<Eigen::VectorXd, Eigen::Unaligned>(v_square_dt_log.data(), v_square_dt_log.size());

            Eigen::MatrixXd VcVv(Vc.rows(), 2);
            VcVv << Vc, Vv;

            for (int i{1}; i < E.size(); ++i)
            {
                // COMPENSATED ENERGY RESTORE.
                E(i) += CoulombFrictionCoeff_log[i-1] * signvdotv_log[i];
                E(i) += ViscousFrictionCoeff_log[i-1] * v_square_dt_log[i];
            }

            VectorXd Mu;
            if (E.size() > windowsize)
            {
                MatrixXd VcVv_toSolve = VcVv.block(E.size() - windowsize, 0, windowsize, 2);
                Mu = VcVv_toSolve.completeOrthogonalDecomposition().pseudoInverse() * E.tail(windowsize);
            }
            else
            {
                Mu = VcVv.completeOrthogonalDecomposition().pseudoInverse() * E;
            }

            CoulombFrictionCoeff = Mu(0);
            ViscousFrictionCoeff = Mu(1);
        }
        else
        {
            CoulombFrictionCoeff = 0;
            ViscousFrictionCoeff = 0;
        }

        CoulombFrictionCoeff_log.push_back(CoulombFrictionCoeff);
        ViscousFrictionCoeff_log.push_back(ViscousFrictionCoeff);

        v_square_dt = 0;
        signvdotv = 0;
        velocity_stack.clear();
        dt_stack.clear();

        Energy_cyclic = Energy;
        friction_coeff_update_required = false;
    }
    
    void run(const double &velocity, const double &torque, const double &velocity_filtered, const double &dt)
    {
        putVelocityandTorque(velocity, torque, velocity_filtered, dt);
        if(detectCycle())
        {
            calculateFrictionCoeff();
        }
    }

    double getViscousFrictionCoeff()
    {
        return ViscousFrictionCoeff;
    }
    
    double getCoulombFrictionCoeff()
    {
        return CoulombFrictionCoeff;
    }

    double getEnergy()
    {
        return Energy;
    }

    double getEnergyCyclic()
    {
        return Energy_cyclic;
    }

private:
    double Velocity{0.0}, Torque{0.0}, Velocity_filtered{0.0}, Energy{0.0}, Energy_cyclic{0.0}, signvdotv{0.0}, v_square_dt{0.0}, ViscousFrictionCoeff{0.0}, CoulombFrictionCoeff{0.0};
    vector<double> velocity_stack, dt_stack;
    bool vel_upper_threshold_reached{false}, vel_lower_threshold_reached{false}, friction_coeff_update_required{false};
    const double vel_upper_threshold{0.2}, vel_lower_threshold{0.05};

    vector<double> Energy_gap_log, signvdotv_log, v_square_dt_log, CoulombFrictionCoeff_log, ViscousFrictionCoeff_log;
};

class EBFC_Stribeck
{
public:
    EBFC_Stribeck()
    {
        // 초기값 설정
        ViscousFrictionCoeff = 0.0;
        CoulombFrictionCoeff = 0.0;
        StribeckFrictionCoeff = 0.0;
        StribeckVelocity = 0.01; // 0이 되면 안되므로 작은 값으로 초기화
    }

    void putVelocityandTorque(const double &velocity, const double &torque, const double &velocity_filtered, const double &dt)
    {
        Velocity = velocity;
        Torque = torque;
        Velocity_filtered = velocity_filtered;
        
        // 에너지 적분
        Energy += torque * velocity * dt;
        
        // 선형 항(Coulomb, Viscous) 적분
        signvdotv += abs(velocity) * dt;      // For Coulomb
        v_square_dt += velocity * velocity * dt; // For Viscous

        // Stribeck 항 계산을 위해 속도와 dt 저장 (한 사이클 동안만 유지)
        velocity_stack.push_back(velocity);
        dt_stack.push_back(dt);
    }

    bool detectCycle()
    {
        if ((!vel_lower_threshold_reached) && (abs(Velocity_filtered) > vel_upper_threshold))
        {
            vel_upper_threshold_reached = true;
        }
        if ((vel_upper_threshold_reached) && (abs(Velocity_filtered) < vel_lower_threshold))
        {
            vel_lower_threshold_reached = true;
        }
        if ((vel_upper_threshold_reached) && (vel_lower_threshold_reached))
        {
            friction_coeff_update_required = true;
            vel_upper_threshold_reached = false;
            vel_lower_threshold_reached = false;
        }
        return friction_coeff_update_required;
    }

    void calculateFrictionCoeff()
    {
        double Energy_gap = Energy - Energy_cyclic;
        
        // PARAMETER - WINDOWSIZE
        int windowsize = 20;

        // 1. 현재 사이클의 로그 저장
        // Stribeck 항은 v_s에 따라 값이 바뀌므로, 여기서는 원본 데이터(velocity_stack)를 통째로 저장해야 함
        // 하지만 EBFC_Mixed 구조를 따르기 위해, 일단 선형 항들만 먼저 로그에 넣습니다.
        Energy_gap_log.push_back(Energy_gap);
        signvdotv_log.push_back(signvdotv);     // Coulomb Regressor
        v_square_dt_log.push_back(v_square_dt); // Viscous Regressor
        
        // Stribeck 계산을 위해 이번 사이클의 속도 프로파일을 통째로 보관
        cycle_velocity_profiles.push_back(velocity_stack);
        cycle_dt_profiles.push_back(dt_stack);

        // 2. 추정 수행 (데이터가 충분할 때)
        if (Energy_gap_log.size() >= 4)
        {
            // Golden Section Search를 통해 최적의 v_s(Stribeck Velocity)를 찾음
            // 내부에서 EBFC_Mixed와 동일한 방식(Pseudo Inverse)으로 나머지 파라미터를 구함
            StribeckVelocity = goldenSectionSearch(0.001, 0.2, windowsize);

            // 최적의 v_s로 최종 파라미터 계산
            Vector3d params = solveLinearLeastSquares(StribeckVelocity, windowsize);
            
            ViscousFrictionCoeff = params(0);
            CoulombFrictionCoeff = params(1);
            StribeckFrictionCoeff = params(2);
        }
        else
        {
            CoulombFrictionCoeff = 0;
            ViscousFrictionCoeff = 0;
            StribeckFrictionCoeff = 0;
        }

        // 3. 결과 로그 저장
        CoulombFrictionCoeff_log.push_back(CoulombFrictionCoeff);
        ViscousFrictionCoeff_log.push_back(ViscousFrictionCoeff);
        StribeckFrictionCoeff_log.push_back(StribeckFrictionCoeff);

        // 4. 변수 초기화
        v_square_dt = 0;
        signvdotv = 0;
        velocity_stack.clear();
        dt_stack.clear();

        Energy_cyclic = Energy;
        friction_coeff_update_required = false;
    }
    
    void run(const double &velocity, const double &torque, const double &velocity_filtered, const double &dt)
    {
        putVelocityandTorque(velocity, torque, velocity_filtered, dt);
        if(detectCycle())
        {
            calculateFrictionCoeff();
        }
    }

    // Getters
    double getViscousFrictionCoeff() { return ViscousFrictionCoeff; }
    double getCoulombFrictionCoeff() { return CoulombFrictionCoeff; }
    double getStribeckFrictionCoeff() { return StribeckFrictionCoeff; }
    double getStribeckVelocity() { return StribeckVelocity; }
    double getEnergy() { return Energy; }
    double getEnergyCyclic() { return Energy_cyclic; }

private:
    // Variables
    double Velocity{0.0}, Torque{0.0}, Velocity_filtered{0.0}, Energy{0.0}, Energy_cyclic{0.0};
    double signvdotv{0.0}, v_square_dt{0.0};
    
    // Estimated Parameters
    double ViscousFrictionCoeff{0.0}, CoulombFrictionCoeff{0.0}, StribeckFrictionCoeff{0.0}, StribeckVelocity{0.0};
    
    // Stacks for current cycle
    vector<double> velocity_stack, dt_stack;
    
    // Thresholds
    bool vel_upper_threshold_reached{false}, vel_lower_threshold_reached{false}, friction_coeff_update_required{false};
    const double vel_upper_threshold{0.2}, vel_lower_threshold{0.05};

    // Logs for History (EBFC_Mixed Style)
    vector<double> Energy_gap_log;
    vector<double> signvdotv_log;   // integral(|v| dt)
    vector<double> v_square_dt_log; // integral(v^2 dt)
    
    // Stribeck 계산을 위해 속도 프로파일 자체를 저장해야 함 (v_s가 바뀌면 적분값도 바뀌므로)
    vector<vector<double>> cycle_velocity_profiles;
    vector<vector<double>> cycle_dt_profiles;

    vector<double> CoulombFrictionCoeff_log;
    vector<double> ViscousFrictionCoeff_log;
    vector<double> StribeckFrictionCoeff_log;


    // --------------------------------------------------------------------------
    // Helper Functions (Optimization)
    // --------------------------------------------------------------------------

    // EBFC_Mixed의 Pseudo Inverse 로직을 포함한 Solver
    Vector3d solveLinearLeastSquares(double vs_val, int windowsize) 
    {
        // 1. Data Preparation
        int N = Energy_gap_log.size();
        int start_idx = 0;
        int current_window_size = N;

        if (N > windowsize) {
            start_idx = N - windowsize;
            current_window_size = windowsize;
        }

        // EBFC_Mixed: Map을 사용하여 VectorXd 생성
        VectorXd E = Map<VectorXd>(Energy_gap_log.data() + start_idx, current_window_size);
        VectorXd Vv = Map<VectorXd>(v_square_dt_log.data() + start_idx, current_window_size); // Viscous
        VectorXd Vc = Map<VectorXd>(signvdotv_log.data() + start_idx, current_window_size);   // Coulomb
        
        // Stribeck Regressor 생성 (v_s에 의존하므로 매번 계산)
        VectorXd Vs(current_window_size);
        double vs_sq = vs_val * vs_val;

        for (int i = 0; i < current_window_size; ++i) {
            int global_idx = start_idx + i;
            double integral_stribeck = 0.0;
            const auto& v_prof = cycle_velocity_profiles[global_idx];
            const auto& dt_prof = cycle_dt_profiles[global_idx];

            for (size_t k = 0; k < v_prof.size(); ++k) {
                // Stribeck Term: exp(-(v/vs)^2) * |v| * dt
                integral_stribeck += std::exp(-(v_prof[k] * v_prof[k]) / vs_sq) * std::abs(v_prof[k]) * dt_prof[k];
            }
            Vs(i) = integral_stribeck;
        }

        // 2. Compensated Energy Restore (EBFC_Mixed Logic)
        // 이전 사이클에서 이미 보상된 에너지를 다시 더해줌으로써 순수 마찰 에너지를 복원
        // (단, 첫 번째 데이터는 이전 로그가 없으므로 제외 - loop start from 1 relative to window?)
        // EBFC_Mixed에서는 전체 로그에 대해 수행하지만, 여기서는 윈도우 내에서만 수행하도록 조정
        
        // 주의: start_idx가 0보다 커야 이전 로그 참조 가능.
        // 전체 E 벡터를 복사해서 작업
        VectorXd E_restored = E;
        
        for (int i = 0; i < current_window_size; ++i) 
        {
            int global_idx = start_idx + i;
            if (global_idx > 0 && global_idx <= CoulombFrictionCoeff_log.size()) 
            {
                // EBFC_Mixed: E(i) += Coeff_log[i-1] * Regressor[i]
                E_restored(i) += CoulombFrictionCoeff_log[global_idx - 1] * Vc(i);
                E_restored(i) += ViscousFrictionCoeff_log[global_idx - 1] * Vv(i);
                // Stribeck 항도 보상
                if (global_idx - 1 < StribeckFrictionCoeff_log.size()) {
                     // Note: Stribeck Regressor는 v_s가 바뀌면 바뀌지만, 
                     // 여기서는 "그 당시 추정했던 값"을 써야 하는지, "현재 v_s 기준"인지가 모호함.
                     // EBFC_Mixed의 의도는 "이미 제어기가 보상해준 에너지"를 더해주는 것이므로
                     // 그 당시의 파라미터 * (현재 재계산된 Regressor) 근사치 사용
                     E_restored(i) += StribeckFrictionCoeff_log[global_idx - 1] * Vs(i);
                }
            }
        }

        // 3. Matrix Construction & Solve
        MatrixXd Regressor(current_window_size, 3);
        Regressor << Vv, Vc, Vs; // [Viscous, Coulomb, Stribeck]

        // Solve: Mu = pinv(Regressor) * E
        Vector3d Mu = Regressor.bdcSvd(ComputeThinU | ComputeThinV).solve(E_restored);
        
        return Mu;
    }

    double costFunction(double vs_candidate, int windowsize) {
        Vector3d params = solveLinearLeastSquares(vs_candidate, windowsize);
        
        // Re-calculate Error to minimize
        int N = Energy_gap_log.size();
        int start_idx = (N > windowsize) ? N - windowsize : 0;
        int current_window_size = (N > windowsize) ? windowsize : N;

        double total_error = 0.0;
        double vs_sq = vs_candidate * vs_candidate;

        for(int i=0; i<current_window_size; ++i) {
            int global_idx = start_idx + i;
            
            // Regressors
            double reg_v = v_square_dt_log[global_idx];
            double reg_c = signvdotv_log[global_idx];
            double reg_s = 0.0;
            
            const auto& v_prof = cycle_velocity_profiles[global_idx];
            const auto& dt_prof = cycle_dt_profiles[global_idx];
            for(size_t k=0; k<v_prof.size(); ++k) {
                reg_s += std::exp(-(v_prof[k]*v_prof[k])/vs_sq) * std::abs(v_prof[k]) * dt_prof[k];
            }

            // Energy Restore Logic (Same as solver)
            double E_target = Energy_gap_log[global_idx];
            if (global_idx > 0 && global_idx <= CoulombFrictionCoeff_log.size()) {
                E_target += CoulombFrictionCoeff_log[global_idx - 1] * reg_c;
                E_target += ViscousFrictionCoeff_log[global_idx - 1] * reg_v;
                if(global_idx-1 < StribeckFrictionCoeff_log.size())
                    E_target += StribeckFrictionCoeff_log[global_idx - 1] * reg_s;
            }

            double E_pred = params(0)*reg_v + params(1)*reg_c + params(2)*reg_s;
            total_error += std::pow(E_target - E_pred, 2);
        }
        
        return total_error;
    }

    double goldenSectionSearch(double a, double b, int windowsize) {
        const double gr = (std::sqrt(5.0) - 1.0) / 2.0;
        double c = b - gr * (b - a);
        double d = a + gr * (b - a);
        double tol = 1e-4;

        double fc = costFunction(c, windowsize);
        double fd = costFunction(d, windowsize);

        while (std::abs(b - a) > tol) {
            if (fc < fd) {
                b = d;
                d = c;
                fd = fc;
                c = b - gr * (b - a);
                fc = costFunction(c, windowsize);
            } else {
                a = c;
                c = d;
                fc = fd;
                d = a + gr * (b - a);
                fd = costFunction(d, windowsize);
            }
        }
        return (b + a) / 2.0;
    }
};

class MultiDOF_EBFC_Coulomb 
{
public:
    MultiDOF_EBFC_Coulomb()
    {
        CoulombFrictionCoeff.setZero();
    }


    void run(const Vector7d &velocity, const Vector7d &torque, const Vector7d &velocity_filtered, const double &dt)
    {
        joint1.putVelocityandTorque(velocity(0), torque(0), velocity_filtered(0), dt);
        joint2.putVelocityandTorque(velocity(1), torque(1), velocity_filtered(1), dt);
        joint3.putVelocityandTorque(velocity(2), torque(2), velocity_filtered(2), dt);
        joint4.putVelocityandTorque(velocity(3), torque(3), velocity_filtered(3), dt);
        joint5.putVelocityandTorque(velocity(4), torque(4), velocity_filtered(4), dt);
        joint6.putVelocityandTorque(velocity(5), torque(5), velocity_filtered(5), dt);
        joint7.putVelocityandTorque(velocity(6), torque(6), velocity_filtered(6), dt);

        if (joint1.detectCycle() && joint2.detectCycle() && joint3.detectCycle()
            && joint4.detectCycle() && joint5.detectCycle() && joint6.detectCycle() && joint7.detectCycle() && velocity_filtered.cwiseAbs().sum() < 0.01)
        {
            joint1.calculateFrictionCoeff();
            joint2.calculateFrictionCoeff();
            joint3.calculateFrictionCoeff();
            joint4.calculateFrictionCoeff();
            joint5.calculateFrictionCoeff();
            joint6.calculateFrictionCoeff();
            joint7.calculateFrictionCoeff();
            cout<<"UPDATED!!!!!!!!!!!!!!!!!!!!!"<<endl;
        }
    }

    Vector7d getCoulombFrictionCoeff()
    {
        CoulombFrictionCoeff << joint1.getCoulombFrictionCoeff(), joint2.getCoulombFrictionCoeff(), joint3.getCoulombFrictionCoeff()
                            , joint4.getCoulombFrictionCoeff(), joint5.getCoulombFrictionCoeff(), joint6.getCoulombFrictionCoeff(), joint7.getCoulombFrictionCoeff();

        return CoulombFrictionCoeff;
    }

private:
    EBFC_Coulomb joint1;
    EBFC_Coulomb joint2;
    EBFC_Coulomb joint3;
    EBFC_Coulomb joint4;
    EBFC_Coulomb joint5;
    EBFC_Coulomb joint6;
    EBFC_Coulomb joint7;

    Vector7d CoulombFrictionCoeff;
};

class MultiDOF_EBFC_Viscous
{
public:
    MultiDOF_EBFC_Viscous()
    {
        ViscousFrictionCoeff.setZero();
    }

    void run(const Vector7d &velocity, const Vector7d &torque, const Vector7d &velocity_filtered, const double &dt)
    {
        joint1.putVelocityandTorque(velocity(0), torque(0), velocity_filtered(0), dt);
        joint2.putVelocityandTorque(velocity(1), torque(1), velocity_filtered(1), dt);
        joint3.putVelocityandTorque(velocity(2), torque(2), velocity_filtered(2), dt);
        joint4.putVelocityandTorque(velocity(3), torque(3), velocity_filtered(3), dt);
        joint5.putVelocityandTorque(velocity(4), torque(4), velocity_filtered(4), dt);
        joint6.putVelocityandTorque(velocity(5), torque(5), velocity_filtered(5), dt);
        joint7.putVelocityandTorque(velocity(6), torque(6), velocity_filtered(6), dt);

        if (joint1.detectCycle() && joint2.detectCycle() && joint3.detectCycle()
            && joint4.detectCycle() && joint5.detectCycle() && joint6.detectCycle() && joint7.detectCycle() && velocity_filtered.cwiseAbs().sum() < 0.1)
        {
            joint1.calculateFrictionCoeff();
            joint2.calculateFrictionCoeff();
            joint3.calculateFrictionCoeff();
            joint4.calculateFrictionCoeff();
            joint5.calculateFrictionCoeff();
            joint6.calculateFrictionCoeff();
            joint7.calculateFrictionCoeff();
            cout<<"UPDATED!!!!!!!!!!!!!!!!!!!!!"<<endl;
        }
    }

    Vector7d getViscousFrictionCoeff()
    {
        ViscousFrictionCoeff << joint1.getViscousFrictionCoeff(), joint2.getViscousFrictionCoeff(), joint3.getViscousFrictionCoeff()
                            , joint4.getViscousFrictionCoeff(), joint5.getViscousFrictionCoeff(), joint6.getViscousFrictionCoeff(), joint7.getViscousFrictionCoeff();

        return ViscousFrictionCoeff;
    }

private:
    EBFC_Viscous joint1;
    EBFC_Viscous joint2;
    EBFC_Viscous joint3;
    EBFC_Viscous joint4;
    EBFC_Viscous joint5;
    EBFC_Viscous joint6;
    EBFC_Viscous joint7;

    Vector7d ViscousFrictionCoeff;
};

class MultiDOF_EBFC_Mixed
{
public:
    MultiDOF_EBFC_Mixed()
    {
        CoulombFrictionCoeff.setZero();
        ViscousFrictionCoeff.setZero();
    }

    void run(const Vector7d &velocity, const Vector7d &torque, const Vector7d &velocity_filtered,  const double &dt)
    {
        joint1.putVelocityandTorque(velocity(0), torque(0), velocity_filtered(0), dt);
        joint2.putVelocityandTorque(velocity(1), torque(1), velocity_filtered(1), dt);
        joint3.putVelocityandTorque(velocity(2), torque(2), velocity_filtered(2), dt);
        joint4.putVelocityandTorque(velocity(3), torque(3), velocity_filtered(3), dt);
        joint5.putVelocityandTorque(velocity(4), torque(4), velocity_filtered(4), dt);
        joint6.putVelocityandTorque(velocity(5), torque(5), velocity_filtered(5), dt);
        joint7.putVelocityandTorque(velocity(6), torque(6), velocity_filtered(6), dt);

        if (joint1.detectCycle() && joint2.detectCycle() && joint3.detectCycle()
            && joint4.detectCycle() && joint5.detectCycle() && joint6.detectCycle() && joint7.detectCycle() && velocity_filtered.cwiseAbs().sum() < 0.01)
        {

            // // - MOST TIME CONSUMING TASK: GRADIENT DESCENT
            // // * LEAVE IT TO WORK ON BACKGROUND BY THREADING AND DETACHING!
            // thread t1(&EBFC_Mixed::calculateFrictionCoeff, &joint1);
            // thread t2(&EBFC_Mixed::calculateFrictionCoeff, &joint2);
            // thread t3(&EBFC_Mixed::calculateFrictionCoeff, &joint3);
            // thread t4(&EBFC_Mixed::calculateFrictionCoeff, &joint4);
            // thread t5(&EBFC_Mixed::calculateFrictionCoeff, &joint5);
            // thread t6(&EBFC_Mixed::calculateFrictionCoeff, &joint6);
            // thread t7(&EBFC_Mixed::calculateFrictionCoeff, &joint7);
            // t1.detach();
            // t2.detach();
            // t3.detach();
            // t4.detach();
            // t5.detach();
            // t6.detach();
            // t7.detach();

            joint1.calculateFrictionCoeff();
            joint2.calculateFrictionCoeff();
            joint3.calculateFrictionCoeff();
            joint4.calculateFrictionCoeff();
            joint5.calculateFrictionCoeff();
            joint6.calculateFrictionCoeff();
            joint7.calculateFrictionCoeff();

            cout<<"FRICTION COEFFICIENT UPDATED!"<<endl;
            cout<<"COULOMB: "
            <<joint1.getCoulombFrictionCoeff()<<", "
            <<joint2.getCoulombFrictionCoeff()<<", "
            <<joint3.getCoulombFrictionCoeff()<<", "
            <<joint4.getCoulombFrictionCoeff()<<", "
            <<joint5.getCoulombFrictionCoeff()<<", "
            <<joint6.getCoulombFrictionCoeff()<<", "
            <<joint7.getCoulombFrictionCoeff()<<endl;
            cout<<"VISCOUS: "
            <<joint1.getViscousFrictionCoeff()<<", "
            <<joint2.getViscousFrictionCoeff()<<", "
            <<joint3.getViscousFrictionCoeff()<<", "
            <<joint4.getViscousFrictionCoeff()<<", "
            <<joint5.getViscousFrictionCoeff()<<", "
            <<joint6.getViscousFrictionCoeff()<<", "
            <<joint7.getViscousFrictionCoeff()<<endl<<endl;

        }
    }

    Vector7d getViscousFrictionCoeff()
    {
        ViscousFrictionCoeff << joint1.getViscousFrictionCoeff(), joint2.getViscousFrictionCoeff(), joint3.getViscousFrictionCoeff()
                            , joint4.getViscousFrictionCoeff(), joint5.getViscousFrictionCoeff(), joint6.getViscousFrictionCoeff(), joint7.getViscousFrictionCoeff();

        return ViscousFrictionCoeff;
    }

    Vector7d getCoulombFrictionCoeff()
    {
        CoulombFrictionCoeff << joint1.getCoulombFrictionCoeff(), joint2.getCoulombFrictionCoeff(), joint3.getCoulombFrictionCoeff()
                            , joint4.getCoulombFrictionCoeff(), joint5.getCoulombFrictionCoeff(), joint6.getCoulombFrictionCoeff(), joint7.getCoulombFrictionCoeff();

        return CoulombFrictionCoeff;
    }

    Vector7d getEnergy()
    {
        Vector7d Energy;
        Energy << joint1.getEnergy(), joint2.getEnergy(), joint3.getEnergy(), joint4.getEnergy(), joint5.getEnergy(), joint6.getEnergy(), joint7.getEnergy();
        return Energy;
    }

    Vector7d getEnergyCyclic()
    {
        Vector7d EnergyCyclic;
        EnergyCyclic << joint1.getEnergyCyclic(), joint2.getEnergyCyclic(), joint3.getEnergyCyclic(), joint4.getEnergyCyclic(), joint5.getEnergyCyclic(), joint6.getEnergyCyclic(), joint7.getEnergyCyclic();
        return EnergyCyclic;
    }

private:
    EBFC_Mixed joint1;
    EBFC_Mixed joint2;
    EBFC_Mixed joint3;
    EBFC_Mixed joint4;
    EBFC_Mixed joint5;
    EBFC_Mixed joint6;
    EBFC_Mixed joint7;

    Vector7d CoulombFrictionCoeff;
    Vector7d ViscousFrictionCoeff;
};

#endif