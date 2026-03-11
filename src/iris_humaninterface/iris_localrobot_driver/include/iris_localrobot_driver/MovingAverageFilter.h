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
#include <vector>  
#include <numeric> 

using namespace Eigen;

class ExponentialMovingAverageFilter
{
private:
    VectorXd input_, input_filtered_;
    double alpha_{0.0};

public:
    ExponentialMovingAverageFilter(const int &numval, const double alpha)
    {
        alpha_ = alpha;
        VectorXd input(numval), input_filtered(numval);
        input.setZero();
        input_filtered.setZero();
        input_ = input;
        input_filtered_ = input_filtered;
    }

    void push(const VectorXd &newinput)
    {
        input_filtered_ = alpha_ * input_filtered_ + (1-alpha_) * newinput;
    }
    
    inline VectorXd getresult() const noexcept
    {
        return input_filtered_;
    }
};



class MovingAverageFilter
{
private:
    int window_size_;
    std::vector<VectorXd> buffer_; 
    VectorXd sum_;                 
    VectorXd average_;             
    int current_index_;            
    int data_count_;               

public:
    MovingAverageFilter(const int& num_val, const int& window_size)
        : window_size_(window_size),
          current_index_(0),
          data_count_(0)
    {
        sum_.setZero(num_val);
        average_.setZero(num_val);
        buffer_.resize(window_size_, VectorXd::Zero(num_val));
    }

    void push(const VectorXd& new_input)
    {
        sum_ -= buffer_[current_index_];
        buffer_[current_index_] = new_input;
        sum_ += new_input;
        current_index_ = (current_index_ + 1) % window_size_;
        
        if (data_count_ < window_size_) {
            data_count_++;
        }
        
        average_ = sum_ / static_cast<double>(data_count_);
    }
    
    inline VectorXd getresult() const noexcept
    {
        return average_;
    }
};


#endif