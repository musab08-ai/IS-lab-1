function metric = apvalumas_roundness(Im)
% Roundness = 4*pi*Area / Perimeter^2 of the largest object (1 = circle)
BW = imbinarize(rgb2gray(Im), 0.95);
BW = imfill(~BW, 'holes');
BW = imopen(BW, strel('disk', 12));
stats = regionprops(BW, 'Area', 'Perimeter');
[~, k] = max([stats.Area]);
metric = 4*pi*stats(k).Area / stats(k).Perimeter^2;
end
