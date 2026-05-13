function [Y_noisy, tau_init, nu_init, w_init] = generate_data_RC()
    rng(7); 

    %% 1. THÔNG SỐ HỆ THỐNG
    I = 64; Tf = 1e-3; N = 256; Ts = 5e-9;
    t = (0:N-1)*Ts;
    fc = 5.9e9; c = 3e8;

    % Tham số đặc thù cho Raised Cosine
    Tp = 20e-9;    % Symbol period (Tương đương độ rộng xung)
    beta = 0.6;    % Roll-off factor (Khớp với cấu trúc md của bạn)

    %% 2. HÌNH HỌC (Giữ nguyên tọa độ bạn đã chọn)
    pos_ant = [0, 0];
    Sc = [-80, 20, 60; 34.6, 10, 50];
    v_car = 20; pos_car = [-50, 10];

    L = size(Sc, 2) + 1;
    tau_true = zeros(1, L); nu_true = zeros(1, L); w_phys = zeros(1, L);

    % Tính toán tham số vật lý (như cũ)
    d_los = norm(pos_ant - pos_car);
    tau_true(1) = d_los/c;
    nu_true(1) = (v_car * fc / c) * ((pos_ant(1) - pos_car(1))/d_los);
    w_phys(1) = 1/d_los;

    for j = 1:size(Sc,2)
        d1 = norm(Sc(:,j)' - pos_car); d2 = norm(pos_ant - Sc(:,j)');
        tau_true(j+1) = (d1 + d2)/c;
        nu_true(j+1) = (v_car * fc / c) * ((Sc(1,j) - pos_car(1))/d1);
        w_phys(j+1) = (0.5 / (d1 + d2)); 
    end
    w_true = w_phys .* exp(1j * 2*pi * rand(1,L));

    %% 3. TẠO TÍN HIỆU 2D VỚI XUNG RAISED COSINE
    Y = zeros(N, I);
    for i = 1:I
        nBurst = i - (I+1)/2;
        for ell = 1:L
            % --- THAY ĐỔI Ở ĐÂY: Công thức Raised Cosine ---
            t_rel = t - tau_true(ell); % Thời gian tương đối so với delay
            
            % Hàm Raised Cosine chuẩn
            u = rc_pulse(t_rel, Tp, beta);
            
            dop = exp(1j * 2*pi * nBurst * nu_true(ell) * Tf);
            Y(:, i) = Y(:, i) + w_true(ell) * dop * u.';
        end
    end

    Y_noisy = awgn(Y, 30, 'measured');

    %% 4. THAM SỐ KHỞI TẠO (Lệch)
    tau_init = tau_true + (randn(1, L) * 1e-9);
    nu_init  = nu_true  + (randn(1, L) * 1);
    w_init   = w_true * 0.95;
  
end

% --- Hàm phụ trợ tạo xung Raised Cosine ---
function p = rc_pulse(t, T, beta)
    p = zeros(size(t));
    for k = 1:length(t)
        tk = t(k);
        if tk == 0
            p(k) = 1;
        elseif abs(tk) == T/(2*beta)
            p(k) = (pi/4) * sinc(1/(2*beta));
        else
            term1 = sinc(tk/T);
            term2 = cos(pi*beta*tk/T) / (1 - (2*beta*tk/T)^2);
            p(k) = term1 * term2;
        end
    end
end