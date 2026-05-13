function [theta_opt, obj_best_hist] = psoTheta_2_real( ...
    l, theta_all, W_mean, Phi_all, x_hat_l, Sigma2,  tau,  md,P,PRI)   
 

 
    % 1) Warm start
    theta_init = theta_all(:,l);


    % 2) PSO hyperparameters
    num_particles  = 100;
    num_iterations = 5000;

    w_max = 0.9;
    w_min = 0.5;
    c1 = 2;
    c2 = 2;

    dim = 2;   % [tau, nu]

    search_min = [100e-9 , -500];
    search_max = [700e-9 ,  500];

    % 3) Early stopping parameters (WINDOW-BASED)
    window  = 600;       % số iteration liên tiếp để kiểm tra hội tụ
    tol_rel = 1e-6;     % phù hợp objective ~ 1e-19


    % 4) Initialize swarm
    particles = repmat(search_min, num_particles, 1) + ...
                rand(num_particles, dim) .* ...
                repmat(search_max - search_min, num_particles, 1);

    velocities = zeros(num_particles, dim);

    pbest = particles;
    pbest_val = -inf(num_particles,1);


    % 5) Force first particle = theta_init
    particles(1,:) = theta_init(:)';
    pbest(1,:)     = particles(1,:);

    pbest_val(1) = objective_function( ...
        particles(1,:), x_hat_l, Sigma2, tau, md, ...
        W_mean(l), Phi_all(l),P,PRI);

    for i = 2:num_particles
        pbest_val(i) = objective_function( ...
            particles(i,:), x_hat_l, Sigma2,  tau,  md, ...
            W_mean(l), Phi_all(l),P,PRI);
    end

    [obj_best, idx_best] = max(pbest_val);
    gbest = pbest(idx_best,:);

 
    % 6) History (DYNAMIC – NO PREALLOCATION)
    obj_best_hist = [];

    
    % 7) PSO main loop
    
    for iter = 1:num_iterations

        % Inertia weight schedule
        w_inertia = w_max - (w_max - w_min) * iter / num_iterations;

        for i = 1:num_particles

            r1 = rand(1,dim);
            r2 = rand(1,dim);

            velocities(i,:) = w_inertia * velocities(i,:) ...
                            + c1 * r1 .* (pbest(i,:) - particles(i,:)) ...
                            + c2 * r2 .* (gbest - particles(i,:));

            particles(i,:) = particles(i,:) + velocities(i,:);

            % Clamp
            particles(i,:) = max(min(particles(i,:), search_max), search_min);

            % Evaluate
            val = objective_function( ...
                particles(i,:), x_hat_l, Sigma2, tau,  md, ...
            W_mean(l), Phi_all(l),P,PRI);

            if val > pbest_val(i)
                pbest(i,:) = particles(i,:);
                pbest_val(i) = val;

                if val > obj_best
                    obj_best = val;
                    gbest = particles(i,:);
                end
            end
        end

        % ---- Save history (REAL data only)
        obj_best_hist(end+1,1) = obj_best;


        % 8) WINDOW-BASED EARLY STOPPING (CORRECT)
        if numel(obj_best_hist) >= window
            recent = obj_best_hist(end-window+1:end);

            rel_change = (max(recent) - min(recent)) / ...
                         max(abs(mean(recent)), 1e-30);

            if rel_change < tol_rel
                fprintf('PSO early stop at iterations %d \n' ,  iter );
                break;
            end
        end
    end

    
    % 9) Output
    theta_opt = gbest(:);

    %% ============================================================
    % 10) Plot convergence
    %% ============================================================
    
    figure;
    plot(1:numel(obj_best_hist), obj_best_hist, 'LineWidth', 2);
    xlabel('Iteration');
    ylabel('Best Objective');
    grid on;
    title('PSO convergence (clean & correct window-based stopping)');

end
