clc; clear; close all;
% === Paso 1: Cargar y preprocesar imagen ===
A = imread('piezas1.jpg');
if size(A, 3) == 3
    A = rgb2gray(A);
end
BW = imbinarize(A);
%BW = imcomplement(BW);
BW = bwareaopen(BW, 30);  % Eliminar pequeños objetos
se = strel('disk', 2);
BW = imclose(BW, se); % Cerrar pequeños agujeros

% === Paso 2: Etiquetar objetos ===
[L, num] = bwlabel(BW);
props = regionprops(L, 'BoundingBox', 'Image');
fprintf('Se detectaron %d objetos.\n', num);

% === Paso 3: Calcular momentos de Hu ===
hu_momentos = zeros(num, 7);
for k = 1:num
    pieza = props(k).Image;
    hu = computeHuMoments(pieza);
    hu_momentos(k, :) = hu;
end

% === Paso 4: Agrupar piezas similares (clustering) ===
% Usa kmeans con estimación automática (puedes ajustar K si sabes cuántas formas hay)
K = min(6, num);  % Usa máximo 6 clusters, o menos si hay pocos objetos
[grupos, C] = kmeans(hu_momentos, K);

% === Paso 5: Mostrar imagen con etiquetas por tipo ===
figure;
imshow(BW);
title('Clasificación automática por forma');
hold on;

% Colores únicos para cada tipo
colores = lines(K);

for k = 1:num
    bb = props(k).BoundingBox;
    x = bb(1) + bb(3)/2;
    y = bb(2) + bb(4)/2;
    tipo = grupos(k);
    text(x, y, sprintf('Tipo %d', tipo), 'Color', colores(tipo,:), ...
         'FontSize', 10, 'FontWeight', 'bold');
end
hold off;

% === Paso 6: Contar número de piezas por tipo ===
fprintf('\nConteo de piezas por tipo detectado:\n');
for t = 1:K
    cantidad = sum(grupos == t);
    fprintf('Tipo %d: %d piezas\n', t, cantidad);
end

% === Función de cálculo de momentos de Hu ===
function hu = computeHuMoments(img)
    img = double(img);
    m00 = sum(img(:));
    [X, Y] = meshgrid(1:size(img,2), 1:size(img,1));
    m10 = sum(sum(X .* img));
    m01 = sum(sum(Y .* img));
    x_bar = m10 / m00;
    y_bar = m01 / m00;

    x = X - x_bar;
    y = Y - y_bar;

    mu20 = sum(sum((x.^2) .* img));
    mu02 = sum(sum((y.^2) .* img));
    mu11 = sum(sum(x .* y .* img));
    mu30 = sum(sum((x.^3) .* img));
    mu03 = sum(sum((y.^3) .* img));
    mu21 = sum(sum((x.^2) .* y .* img));
    mu12 = sum(sum(x .* (y.^2) .* img));

    eta20 = mu20 / m00^2;
    eta02 = mu02 / m00^2;
    eta11 = mu11 / m00^2;
    eta30 = mu30 / m00^2.5;
    eta03 = mu03 / m00^2.5;
    eta21 = mu21 / m00^2.5;
    eta12 = mu12 / m00^2.5;

    hu(1) = eta20 + eta02;
    hu(2) = (eta20 - eta02)^2 + 4*eta11^2;
    hu(3) = (eta30 - 3*eta12)^2 + (3*eta21 - eta03)^2;
    hu(4) = (eta30 + eta12)^2 + (eta21 + eta03)^2;
    hu(5) = (eta30 - 3*eta12)*(eta30 + eta12)*((eta30 + eta12)^2 - 3*(eta21 + eta03)^2) + ...
            (3*eta21 - eta03)*(eta21 + eta03)*(3*(eta30 + eta12)^2 - (eta21 + eta03)^2);
    hu(6) = (eta20 - eta02)*((eta30 + eta12)^2 - (eta21 + eta03)^2) + ...
            4*eta11*(eta30 + eta12)*(eta21 + eta03);
    hu(7) = (3*eta21 - eta03)*(eta30 + eta12)*((eta30 + eta12)^2 - 3*(eta21 + eta03)^2) - ...
            (eta30 - 3*eta12)*(eta21 + eta03)*(3*(eta30 + eta12)^2 - (eta21 + eta03)^2);
end
