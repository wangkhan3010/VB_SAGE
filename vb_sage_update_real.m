function [theta_all,W_mean,  Phi_all, alpha_all, L_hat] = ...
    vb_sage_update_real(theta_prev, W_prev, Phi_prev, alpha_prev, L_hat, x,Sigma2,P,N)

   %% đổi ngược new về all để khớp với bài này
 theta_all = theta_prev ;
 W_mean =  W_prev;
 Phi_all = Phi_prev;
 alpha_all = alpha_prev;



   %% ===== Chuẩn bị dữ liệu (khởi tạo như bạn đã cung cấp) =====
    rng(0);   
    Ts      = 5e-9; % Sampling period
    PRI = 1e-3; 
    tau     = (0:N-1)*Ts;

    md = struct();
    md.Tp = 20e-9;
    md.beta = 0.6;
    md.fc = 5.9e9;
    md.type = 'RC';
    md.use_stored_pulse = 0;
    md.beta_eff = 0;

    L=4;
    for l = 1:L
    s_mat = signal_component(theta_all(:,l), tau, P, PRI, md);
    s_vec = s_mat(:);
    sHs = real(s_vec' * s_vec);
    
    % Khởi tạo Phi dựa trên SNR thực tế của mô phỏng
    % alpha_init thường chọn nhỏ (ví dụ 0.1)
    Phi_all(l) = 1 / ( (sHs / Sigma2) ); 
    
    % Tiện thể tính luôn W_init (Mean) để PSO có hạt giống tốt
    % W_mean(l) = (s_vec' * x_hat_l) / (sHs + Sigma2 * alpha_init);
end
  

    % ===== Lưu số component ban đầu =====
    L_old = L_hat;

    % ===== Mảng đánh dấu component hợp lệ =====
    is_valid = true(1, L_old);
    % ===== Reset hidden data cho vòng update =====
    x_hat_prev = [];   % x_hat_prev để gán x_hat_l của component kế tiếp
    %  x_hat_1 = x

    % ===== Vòng update từng component (KHÔNG prune) =====
    for l = 1:L_old
         fprintf('\n=== Cập nhật component l = %d ===\n', l);

        % --------------------------------------------------
        % (1) Hidden data update (SAGE)
        % --------------------------------------------------
        [x_hat_l] = compute_xhat_pair( ...
            theta_all, W_mean, l, x,  tau, md, P, PRI );

      

        % --------------------------------------------------
        % (2) Update theta_l (PSO)
        % --------------------------------------------------
        theta_opt = psoTheta_lan_2( ...
    l, theta_all, W_mean, Phi_all, x_hat_l, Sigma2,  tau,  md, P, PRI) ; 

        % --------------------------------------------------
        % (3) Update w_l, Phi_l, alpha_l
        % --------------------------------------------------
        [w_l, Phi_l, alpha_l] = update_wPhi_alpha_fixed_2( ...
            theta_all, l, x_hat_l, Sigma2,  tau,P,PRI ,md, alpha_all(l));

        % --------------------------------------------------
        % (4) Trimming condition (KHÔNG prune ở đây)
        % --------------------------------------------------
        s_mat = signal_component(theta_opt,  tau,P,PRI,  md);
        s_vec_l = reshape(s_mat, [], 1);

        SNR_th = 15;   % ví dụ 3 dB
        [valid] = is_valid_fixed(s_vec_l, x_hat_l, Sigma2, W_mean, Phi_all,l,SNR_th);

        % --------------------------------------------------
        % (5) Lưu kết quả tạm
        % --------------------------------------------------
        if valid
             fprintf('Giữ component l=%d \n', l);
            theta_all(:, l) = theta_opt;
            W_mean(l)       = w_l;
            Phi_all(l)      = Phi_l;
            alpha_all(l)    = alpha_l;
        else
            fprintf('Loại bỏ component l=%d \n', l);
            is_valid(l) = false;   % chỉ đánh dấu
        end

    end

    % ======================================================
    % (6) PRUNE SAU KHI DUYỆT XONG TOÀN BỘ COMPONENT
    % ======================================================
    theta_all = theta_all(:, is_valid);
    W_mean    = W_mean(is_valid);
    Phi_all   = Phi_all(is_valid);
    alpha_all = alpha_all(is_valid);

    L_hat = sum(is_valid);

    fprintf('\n>>> Sau pruning: L_hat = %d components\n', L_hat);
end