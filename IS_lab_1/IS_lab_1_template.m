% IS Lab 1: Perceptron (main task) + Naive Bayes (additional task)
% Features (colour, roundness) are computed from the images.
% Needs: Image Processing Toolbox + Statistics and Machine Learning Toolbox.
clear; close all; clc;

%% 1. Read images and compute features
apple_files = {'apple_04.jpg','apple_05.jpg','apple_06.jpg','apple_07.jpg', ...
               'apple_11.jpg','apple_12.jpg','apple_13.jpg','apple_17.jpg','apple_19.jpg'};
pear_files  = {'pear_01.jpg','pear_02.jpg','pear_03.jpg','pear_09.jpg'};
files = [apple_files pear_files];
names = {'A1','A2','A3','A4','A5','A6','A7','A8','A9','P1','P2','P3','P4'};
n = numel(files);

x1all = zeros(n,1);                  % colour
x2all = zeros(n,1);                  % roundness
for i = 1:n
    if ~isfile(files{i}), error('Missing image: %s', files{i}); end
    img = imread(files{i});
    x1all(i) = spalva_color(img);
    x2all(i) = apvalumas_roundness(img);
end
X = [x1all x2all];
d = [ones(9,1); -ones(4,1)];         % 1 = apple, -1 = pear

%% 2. Training set (A1,A2,A3,P1,P2) and test set (A4..A9,P3,P4)
train_idx = [1 2 3 10 11];
test_idx  = setdiff(1:n, train_idx);
Xtr = X(train_idx,:);  dtr = d(train_idx);
Xte = X(test_idx,:);   dte = d(test_idx);

%% 3. Single Perceptron
w1 = randn(1);  w2 = randn(1);  b = randn(1);   % random start
eta = 0.3;
for epoch = 1:10000
    total_err = 0;
    for i = 1:numel(dtr)
        v = w1*Xtr(i,1) + w2*Xtr(i,2) + b;
        if v > 0, y = 1; else, y = -1; end
        e = dtr(i) - y;
        w1 = w1 + eta*e*Xtr(i,1);
        w2 = w2 + eta*e*Xtr(i,2);
        b  = b  + eta*e;
        total_err = total_err + abs(e);
    end
    if total_err == 0, break; end
end
fprintf('--- Perceptron ---\n');
fprintf('Epochs: %d, training error: %d\n', epoch, total_err);
fprintf('w1 = %.4f, w2 = %.4f, b = %.4f\n', w1, w2, b);
pred_p = ones(numel(dte),1);
for i = 1:numel(dte)
    if w1*Xte(i,1) + w2*Xte(i,2) + b > 0, pred_p(i) = 1; else, pred_p(i) = -1; end
    if pred_p(i) == 1, s = 'Apple'; else, s = 'Pear'; end
    fprintf('Test %s: %s\n', names{test_idx(i)}, s);
end
fprintf('Perceptron test accuracy: %.1f %%\n\n', 100*mean(pred_p == dte));

%% 4. Naive Bayes (Gaussian)
model   = fitcnb(Xtr, dtr);
pred_nb = predict(model, Xte);
fprintf('--- Naive Bayes ---\n');
for i = 1:numel(dte)
    if pred_nb(i) == 1, s = 'Apple'; else, s = 'Pear'; end
    fprintf('Test %s: %s\n', names{test_idx(i)}, s);
end
fprintf('Naive Bayes test accuracy: %.1f %%\n', 100*mean(pred_nb == dte));

%% 5. Plot
figure; hold on; grid on;
plot(Xtr(dtr==1,1),  Xtr(dtr==1,2),  'ro', 'MarkerFaceColor','r');
plot(Xtr(dtr==-1,1), Xtr(dtr==-1,2), 'bo', 'MarkerFaceColor','b');
plot(Xte(dte==1,1),  Xte(dte==1,2),  'r^');
plot(Xte(dte==-1,1), Xte(dte==-1,2), 'b^');
xr = [min(X(:,1))-0.05, max(X(:,1))+0.05];
plot(xr, -(w1*xr + b)/w2, 'k-', 'LineWidth', 1.5);
ylim([min(X(:,2))-0.05, max(X(:,2))+0.05]);
xlabel('x1 (colour)'); ylabel('x2 (roundness)');
legend('Apple train','Pear train','Apple test','Pear test','Decision line','Location','best');
title('Perceptron classification of apples and pears');
