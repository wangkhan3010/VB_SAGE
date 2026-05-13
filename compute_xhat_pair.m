function x_hat_l = compute_xhat_pair(theta_all, W_mean, l, x, tau_fast, md, P, PRI)
% COMPUTE_XHAT_PAIR (SAGE recursion - fixed)
% Tính toán Hidden Data cho component l
% Luôn tính toán lại từ tín hiệu tổng x để đảm bảo 
% ăn được giá trị theta_all và W_mean mới nhất từ vòng lặp trước.

    L = size(theta_all, 2);
    
    % Bắt đầu bằng tín hiệu tổng x
    x_hat_l = x; 
    
    for k = 1:L
        % Bỏ qua đường truyền hiện tại l, chỉ trừ đi các đường truyền KHÁC
        if k == l
            continue; 
        end
        
        % Nếu Gain bằng 0 hoặc NaN (đường truyền đã bị Pruning) thì bỏ qua
        if W_mean(k) == 0 || isnan(W_mean(k))
            continue; 
        end
        
        % Tạo lại tín hiệu của đường truyền k
        s_k = signal_component(theta_all(:,k), tau_fast, P, PRI, md);
        
        % Trừ phần đóng góp của đường k ra khỏi tín hiệu tổng
        x_hat_l = x_hat_l - W_mean(k) * reshape(s_k, [], 1);
    end
end