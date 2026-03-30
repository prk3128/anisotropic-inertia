/*********************************************************************
 Interactive Robotic Systems Lab
 Korea Advanced Institute of Science and Technology
 Prof. JeeHwan Ryu
 *********************************************************************
 \remarks		...
 \file		MovingAverageFilter.h
 \author	Joong-Ku Lee
 \date		MAR 03, 2022
 *********************************************************************/
#ifndef MOVINGAVERAGEFILTER_H
#define MOVINGAVERAGEFILTER_H

#include <Eigen/Dense>
#include <array>

using namespace Eigen;

class MovingAverageFilter
{
private:
    VectorXd input_, input_filtered_, derivative_, new_derivative_, previous_derivative_, max_d_, min_d_;
    double alpha_{0.0};
    double axis_number = 0.0;

public:
    MovingAverageFilter(const int &numval, const double alpha)
    {
        alpha_ = alpha;
        VectorXd input(numval), input_filtered(numval);
        VectorXd derivative(numval), new_derivative(numval), previous_derivative(numval), max_d(numval), min_d(numval);

        input.setZero();
        input_filtered.setZero();
        derivative.setZero();
        new_derivative.setZero();
        previous_derivative.setZero();
        max_d.setZero();
        min_d.setZero();

        input_ = input;
        input_filtered_ = input_filtered;
        derivative_ = derivative;
        max_d_ = max_d;
        min_d_ = min_d;
        axis_number = numval;
        new_derivative_ = new_derivative;
        previous_derivative_ = previous_derivative;
    }

    void push(const VectorXd &newinput)
    {
        input_filtered_ = alpha_ * input_filtered_ + (1-alpha_) * newinput;
    }

    void NMF(const VectorXd &q_input , const VectorXd &q_input_prev, const double sampling_period){
        
        for(int i =0; i< axis_number ; i++){
            derivative_[i] = (q_input[i] - q_input_prev[i])/sampling_period;

            if(derivative_[i] > max_d_[i]){
                new_derivative_[i] = max_d_[i];
            }else if(derivative_[i] < min_d_[i]){
                new_derivative_[i] = min_d_[i];
            }else{
                new_derivative_[i] = derivative_[i];
            }
            if(derivative_[i] > previous_derivative_[i]){
                max_d_[i] = derivative_[i];
                min_d_[i] = previous_derivative_[i];
            }else{
                max_d_[i] = previous_derivative_[i];
                min_d_[i] = derivative_[i];
            }
        }
        previous_derivative_ = derivative_;

        // if(derivative > previous_derivative){
        //     max_d = derivative;
        //     min_d = previous_derivative;
        // }else{
        //     max_d = previous_derivative;
        //     min_d = derivative;
        // }
        // previous_derivative = derivative;
    }
    
    inline VectorXd getresult() const noexcept
    {
        return input_filtered_;
    }

    inline VectorXd get_NMF_result() const noexcept
    {
        return new_derivative_;
    }

    inline VectorXd get_NMF_unfiltered_result() const noexcept
    {
        return derivative_;
    }

};


#endif