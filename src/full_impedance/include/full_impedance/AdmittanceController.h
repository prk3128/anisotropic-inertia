/*********************************************************************
 Interactive Robotic Systems Lab
 Korea Advanced Institute of Science and Technology
 Prof. JeeHwan Ryu
 *********************************************************************
 \remarks		...
 \file		AdmittanceController.cpp
 \author	Joong-Ku Lee
 \date		MAY 15, 2023
 *********************************************************************/

#include "eigen3/Eigen/Core"
#include "eigen3/Eigen/Geometry"
#include "eigen3/Eigen/Dense"
#include <unsupported/Eigen/MatrixFunctions>

using namespace Eigen;
using namespace std;

typedef Matrix<double, 7, 1> Vector7d;  
typedef Matrix<double, 6, 1> Vector6d;
typedef Matrix<double, 6, 6> Matrix6d;

enum class ExpressedFrame
{
    WORLD,
    EE
};

class CartesianAdmittanceModel 
{
    private:
        double dt_;
        Matrix6d M_, B_, K_; // Expressed in EE frame 

        Vector6d DesiredAcc_WorldToTCP_Adm_;
        Vector6d DesiredTwist_WorldToTCP_Adm_;
        Affine3d DesiredPose_WorldToTCP_Adm_;

    public:
        CartesianAdmittanceModel()
        {    
            DesiredAcc_WorldToTCP_Adm_.setZero();    
            DesiredTwist_WorldToTCP_Adm_.setZero();
            DesiredPose_WorldToTCP_Adm_.translation().setZero();
            DesiredPose_WorldToTCP_Adm_.linear().setIdentity();
        }

        void SetParam(MatrixXd M, MatrixXd B, MatrixXd K, const double &dt)
        {
            M_ = M;
            B_ = B;
            K_ = K;
            dt_ = dt;
        }

        inline Eigen::Matrix3d skew(const Eigen::Vector3d &v) {
            Eigen::Matrix3d skew_mat;
            skew_mat << 0, -v.z(), v.y(),
                    v.z(), 0, -v.x(),
                    -v.y(), v.x(), 0;
            return skew_mat;
        }

        inline Eigen::Vector3d vex(const Eigen::Matrix3d &m) {
            return 0.5 * Eigen::Vector3d{
                                m(2,1)-m(1,2),
                                m(0,2)-m(2,0),
                                m(1,0)-m(0,1)
            };
        }

        void SetInitialPose(Affine3d Pose_WorldToTCP){
            DesiredPose_WorldToTCP_Adm_ = Pose_WorldToTCP;
        }

        Matrix6d ComputeInertiaInWorld(Matrix6d EE_Md, Affine3d Pose_WorldToTCP)
        {
            Matrix6d T_ = Matrix6d::Zero();
            T_.topLeftCorner(3,3) = Pose_WorldToTCP.linear();
            T_.bottomRightCorner(3,3) = Pose_WorldToTCP.linear();
            Matrix6d World_Md = T_ * EE_Md * T_.transpose();

            return World_Md;
        }

        Matrix6d GetInertiaDesiredInWorld(Affine3d Pose_WorldToTCP)
        {
            // return ComputeInertiaInWorld(this->M_, Pose_WorldToTCP);
            return this->M_;
        }

        Matrix6d GetDampingDesiredInWorld(Affine3d Pose_WorldToTCP)
        {
            return this->B_;
        }

        Matrix6d GetStiffnessDesiredInWorld(Affine3d Pose_WorldToTCP)
        {
            return this->K_;
        }

};

class AdmittanceController
{
private:
    double dt_;
    Matrix6d M_, B_, K_;

    double m;
    Vector3d EE_x_Cload;
    Matrix3d EE_I_com;
    Matrix3d EE_I;
    Matrix6d EE_Md;

    Vector6d DesiredAcc_WorldToTCP_Adm_;
    Vector6d DesiredTwist_WorldToTCP_Adm_;
    Affine3d DesiredPose_WorldToTCP_Adm_;

    Vector6d Fs_; // TDPA 

public:
    AdmittanceController()
    {    
        DesiredAcc_WorldToTCP_Adm_.setZero();    
        DesiredTwist_WorldToTCP_Adm_.setZero();
        DesiredPose_WorldToTCP_Adm_.translation().setZero();
        DesiredPose_WorldToTCP_Adm_.linear().setIdentity();
    }

    void SetParam(MatrixXd M, MatrixXd B, MatrixXd K, const double &dt)
    {
        M_ = M;
        B_ = B;
        K_ = K;
        dt_ = dt;
    }

    void SetLoadParam(double m, Vector3d EE_x_Cload, Matrix3d I_com)
    {
        this->m = m;
        this->EE_x_Cload = EE_x_Cload;
        this->EE_I_com = I_com;
        this->EE_I = EE_I_com + m * (EE_x_Cload.dot(EE_x_Cload) * Matrix3d::Identity() - EE_x_Cload * EE_x_Cload.transpose());

        this->EE_Md.setZero();
        this->EE_Md.topLeftCorner(3,3) = Matrix3d::Identity() * m;
        this->EE_Md.bottomRightCorner(3,3) = this->EE_I;
        this->EE_Md.topRightCorner(3,3) = -m*skew(EE_x_Cload);
        this->EE_Md.bottomLeftCorner(3,3) = m*skew(EE_x_Cload);
        
        std::cout << "EE_Md: "<< std::endl << this->EE_Md << std::endl;
    }

    inline Eigen::Matrix3d skew(const Eigen::Vector3d &v) {
        Eigen::Matrix3d skew_mat;
        skew_mat << 0, -v.z(), v.y(),
                v.z(), 0, -v.x(),
                -v.y(), v.x(), 0;
        return skew_mat;
    }

    inline Eigen::Vector3d vex(const Eigen::Matrix3d &m) {
        return 0.5 * Eigen::Vector3d{
                            m(2,1)-m(1,2),
                            m(0,2)-m(2,0),
                            m(1,0)-m(0,1)
        };
    }

    void SetInitialPose(Affine3d Pose_WorldToTCP){
        DesiredPose_WorldToTCP_Adm_ = Pose_WorldToTCP;
    }

    Matrix6d ComputeInertiaInWorld(Matrix6d EE_Md, Affine3d Pose_WorldToTCP)
    {
        Matrix6d T_ = Matrix6d::Zero();
        T_.topLeftCorner(3,3) = Pose_WorldToTCP.linear();
        T_.bottomRightCorner(3,3) = Pose_WorldToTCP.linear();
        Matrix6d World_Md = T_ * EE_Md * T_.transpose();

        return World_Md;
    }

    void ComputeAdmittance(Affine3d Pose_WorldToTCP, Vector6d Wrench_Ext_TCP_WorldFrame, Affine3d DesiredPose_WorldToTCP)
    {
        // if (DesiredPose_WorldToTCP_Adm_.linear().isIdentity() && DesiredPose_WorldToTCP_Adm_.translation().isZero())
        // {
        //     DesiredPose_WorldToTCP_Adm_ = Pose_WorldToTCP;
        // } 

        Vector6d error;
        // Translation Error
        error.head(3) = DesiredPose_WorldToTCP.translation() - Pose_WorldToTCP.translation();

        // Orientation Error    
        Quaterniond Quat_BaseToEE(Pose_WorldToTCP.linear());
        Quaterniond DesiredQuat_BaseToEE(DesiredPose_WorldToTCP.linear());
        if(DesiredQuat_BaseToEE.coeffs().dot(Quat_BaseToEE.coeffs()) < 0.0)
        {
            Quat_BaseToEE.coeffs() << -Quat_BaseToEE.coeffs();
        }
        Quaterniond Quat_Error (Quat_BaseToEE.inverse() * DesiredQuat_BaseToEE);
        if(Quat_Error.coeffs().norm() > 1e-3)
        {
            Quat_Error.coeffs() << Quat_Error.coeffs()/Quat_Error.coeffs().norm();
        }
        AngleAxisd AngleAxis_Error(Quat_Error);
        error.tail(3) << Pose_WorldToTCP.linear() * (AngleAxis_Error.axis() * AngleAxis_Error.angle());

        Vector6d Spring = K_ * error;
        Vector6d Damper = B_ * DesiredTwist_WorldToTCP_Adm_; 
        Fs_ = Spring - Damper; 

        
        Matrix6d World_Md = ComputeInertiaInWorld(EE_Md, Pose_WorldToTCP);
        // std::cout << "World_Md: "<< std::endl << World_Md << std::endl;

        // DesiredAcc_WorldToTCP_Adm_ = M_.inverse() * (Fs_ + Wrench_Ext_TCP_WorldFrame);
        DesiredAcc_WorldToTCP_Adm_ = World_Md.inverse() * (Fs_ + Wrench_Ext_TCP_WorldFrame);
        DesiredTwist_WorldToTCP_Adm_ += DesiredAcc_WorldToTCP_Adm_* dt_;


        DesiredPose_WorldToTCP_Adm_.translation() += DesiredTwist_WorldToTCP_Adm_.head(3) * dt_;
        DesiredPose_WorldToTCP_Adm_.linear() = DesiredPose_WorldToTCP_Adm_.linear() * skew(Pose_WorldToTCP.linear().transpose() * DesiredTwist_WorldToTCP_Adm_.tail(3) * dt_).exp();
    }

    Affine3d getDesiredPose()
    {
        return DesiredPose_WorldToTCP_Adm_;
    }


};