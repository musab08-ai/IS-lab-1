function hsv_value = spalva_color(Im)
% Mean hue (HSV) of the fruit region of an RGB image
BW = imbinarize(rgb2gray(Im), 0.95);   % background is nearly white
BW = imfill(~BW, 'holes');             % fruit = not background, fill holes
BW = imopen(BW, strel('disk', 12));    % remove small objects (stalk, noise)
hsv_im = rgb2hsv(Im);
H = hsv_im(:,:,1);
hsv_value = mean(H(BW));
end
