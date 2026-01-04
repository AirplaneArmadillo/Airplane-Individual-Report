clear;
clc;
close all;
D_true = 0.5;% The value of D we will use to simulate data

theta0 = 0.0; %Initial angle
s0 = 1.0; %Initial speed
x0 = 0.0;       
y0 = 0.0;       

Y0 = [theta0;s0; x0; y0];

t_end = 20; % How long the simulation will run for
N = 60; % The number of observed points
t_obs = linspace(0, t_end, N)'; 

sigma = 0.1; %Noise standard deviation (set 0 for no noise)
RelTol = 1e-8;
AbsTol = 1e-10;
opts_ode = odeset('RelTol', RelTol, 'AbsTol', AbsTol);

[x_true, y_true] = simulate_xy(t_obs, D_true, Y0, opts_ode);

% Add noise to create simulated data
rng(1)
x_obs = x_true + sigma * randn(size(x_true));
y_obs = y_true + sigma * randn(size(y_true));

wx = 1.0;
wy = 1.0;

% Cost function
J = @(D) cost_J(D, t_obs, x_obs, y_obs, wx, wy, Y0, opts_ode);

%Find the estimate for D by minimising J(D)
D_min = 0.0;
D_max = 2.0;

D_estimate = fminbnd(J, D_min, D_max);

fprintf('\nResults:\n');
fprintf('  D_true = %.4f\n', D_true);
fprintf('  D_estimate  = %.4f\n\n', D_estimate);

%Plot simulated data against best fit trajectory

[x_estimate, y_estimate] = simulate_xy(t_obs, D_estimate, Y0, opts_ode);

figure(1);
hold on;
grid on;
plot(x_obs, y_obs, 'o', 'MarkerSize', 5);
plot(x_estimate, y_estimate, '-', 'LineWidth', 2);
xlabel('x');
ylabel('y');
title('Simulated data vs best fit trajectory');
legend('Simulated data', ['Best fit (D = ' num2str(D_estimate, '%.3f') ')'], 'Location', 'best');

%Plot the J(D) across a grid

num_points = 250;
D_grid = linspace(D_min, D_max, num_points);
J_grid = zeros(size(D_grid));

for i = 1:num_points
    D_test = D_grid(i);
    J_grid(i) = J(D_test);
end

figure(2);
hold on;
grid on;
plot(D_grid, J_grid, 'LineWidth', 2);
plot(D_estimate, J(D_estimate), 'o', 'MarkerSize', 7, 'LineWidth', 1.5);
xlabel('D');
ylabel('J(D)');
title('Least-squares cost function J(D) vs D');
legend('J(D)', 'Minimum at D\_hat', 'Location', 'best');

function [x_samp, y_samp] = simulate_xy(t_samp, D, Y0, opts_ode)
%Solve ODE system for given D
    tspan = [min(t_samp), max(t_samp)];
    odefun = @(t,Y) glide_ode(t,Y,D);
    sol = ode45(odefun, tspan, Y0, opts_ode);

    %evaluate the solution at the sample times
    Y = deval(sol, t_samp);
    x_samp = Y(3,:).';
    y_samp = Y(4,:).';
end

function Jval = cost_J(D, t_obs, x_obs, y_obs, wx, wy, Y0, opts_ode)
%Least-squares error between model trajectory and observed data.
    %D can't be negative
    if D < 0
        D = 0;
    end

    [x_mod, y_mod] = simulate_xy(t_obs, D, Y0, opts_ode);
    rx = x_mod - x_obs;
    ry = y_mod - y_obs;
    Jval = sum(wx * rx.^2 + wy * ry.^2);
end

function dY = glide_ode(~, Y, D)

    theta = Y(1);
    s     = Y(2);
    dtheta = (s^2 - cos(theta)) / s;
    ds     = -sin(theta) - D * s^2;
    dx = s * cos(theta);
    dy = s * sin(theta);
    dY = [dtheta; ds; dx; dy];
end
