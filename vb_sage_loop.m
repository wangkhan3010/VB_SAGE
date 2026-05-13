function [theta_all, W_mean, Phi_all, alpha_all, x_hat_prev, iter] = vb_sage_loop(maxIter, tol_tau, tol_nu)

if nargin < 1 || isempty(maxIter); maxIter = 20; end
if nargin < 2 || isempty(tol_tau); tol_tau = 2e-9; end
if nargin < 3 || isempty(tol_nu); tol_nu = 2; end

%% ===== Chuẩn bị dữ liệu (khởi tạo như bạn đã cung cấp) =====
rng(0);
 M = 1;  % số anten
[Y_noisy, tau_init, nu_init, w_init] = generate_data_RC();

x = Y_noisy(:);

%số snapshot
P = size(Y_noisy,2);
%số mẫu
N = size (Y_noisy,1);

    %% ===== Ước lượng ma trận hiệp phương sai nhiễu Σ =====
    
    % Chọn đoạn tail chỉ chứa nhiễu (bạn thay đổi tùy tín hiệu thực)
    tail_range = 1:28;          
    noise_tail = Y_noisy(1:M, tail_range);   % 1 pulse x N_tail
    % Loại bỏ mean trên từng pulse
    noise_tail = noise_tail - mean(noise_tail, 2);
    % Tính variance theo từng pulse
    sigma2_per_ant = mean((abs(noise_tail).^2), 2);   % 1 x 1
    % Noise variance theo mô hình bài báo: spatially white -> dùng trung bình chung
    Sigma2 = mean(sigma2_per_ant);   % scalar sigma^2
    Sigma2 = max(Sigma2, 1e-12);
%%

L = 4;
L_hat = 4;
% load('du_lieu_24_4_ver2.mat','tau0','nu0','alpha'); %alpha ở đây là gain


theta_all = [tau_init; nu_init];             % kích thước 2 x L  
W_mean = w_init;                       % 1 x L (hoặc L x 1) tuỳ bạn khởi tạo
alpha_all = (1e-6) * ones(1, L);
x_hat_prev = []; % vòng 1 sẽ dùng x_hat là rỗng
Phi_all = (1e-6) * ones(1, L);




%% Chuẩn bị biến trước vòng lặp
theta_prev = theta_all;
W_prev = W_mean;
Phi_prev = Phi_all;
alpha_prev = alpha_all;

converged = false;

%% Vòng lặp chính
for iter = 1:maxIter
   fprintf('================================================\n');
    fprintf('VB-SAGE LOOP:Bắt đầu vòng : %d:\n', iter);
    fprintf('================================================\n');
    [theta_new, W_new, Phi_new, alpha_new, L_hat] = ...
        vb_sage_update_real(theta_prev, W_prev, Phi_prev, alpha_prev, L_hat, x,Sigma2,P,N);

    % ===== kiểm tra hội tụ =====
    nmin = min(size(theta_prev,2), size(theta_new,2));

    d_tau = max(abs(theta_new(1,1:nmin) - theta_prev(1,1:nmin)));
    d_nu = max(abs(theta_new(2,1:nmin) - theta_prev(2,1:nmin)));  % Đã đổi từ d_phi thành d_nu

   converged = all(d_tau <= tol_tau) && all(d_nu <= tol_nu);  % Đã đổi từ tol_phi thành tol_nu

    if converged
        theta_all = theta_new;
        W_mean    = W_new;
        Phi_all   = Phi_new;
        alpha_all = alpha_new;
        break;
    end
    fprintf('================================================\n');
    fprintf('VB-SAGE LOOP: Kết thúc vòng %d converged = %d\n', iter, converged);
    fprintf('================================================\n');
    % Nếu chưa hội tụ, chuẩn bị cho vòng kế tiếp
    theta_prev = theta_new;
    W_prev     = W_new;
    Phi_prev   = Phi_new;
    alpha_prev = alpha_new;
end





% Nếu kết thúc vòng for mà chưa thiết theta_all (chưa hội tụ), gán trạng thái cuối cùng
if ~exist('theta_all','var')
    theta_all = theta_prev;
    W_mean    = W_prev;
    Phi_all   = Phi_prev;
    alpha_all = alpha_prev;
    % x_hat_prev đã được cập nhật
end

fprintf('======================================================\n');
fprintf('======================================================\n');
fprintf('VB-SAGE LOOP: Kết thúc sau %d vòng , converged = %d\n', iter, converged);
fprintf('======================================================\n');
fprintf('======================================================\n');

end


