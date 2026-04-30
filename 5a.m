% ucitavam dataset, slike su po folderima gde je ime foldera = klasa
datasetPath = '../slikePrirode';
imds = imageDatastore(datasetPath, 'IncludeSubfolders', true, 'LabelSource', 'foldernames');

% resize svih slika na 128x128 jer to trazi specifikacija
imds.ReadFcn = @(x) imresize(imread(x), [128 128]);

% koliko imam klasa
numClasses = numel(categories(imds.Labels));
disp(['Broj klasa: ', num2str(numClasses)]);

% podela 80% train, 10% val, 10% test
[imdsTrain, imdsRest] = splitEachLabel(imds, 0.8, 'randomized');
[imdsVal, imdsTest] = splitEachLabel(imdsRest, 0.5, 'randomized');

% prikaz 16 random slika
fig = figure('Visible', 'off');
idx = randperm(numel(imds.Files), 16);
for i = 1:16
    subplot(4,4,i);
    img = readimage(imds, idx(i));
    imshow(img);
    title(char(imds.Labels(idx(i))));
end
sgtitle('16 random slika iz dataseta');
saveas(fig, 'sample_images.png');
close(fig);

% definisem CNN/FCNN arhitekturu po specifikaciji
% 4 conv sloja sa 12, 24, 48, 96 filtera
% 1 skriveni sloj sa 256 neurona
layers = [
    imageInputLayer([128 128 3], 'Name', 'input')
    
    convolution2dLayer(3, 12, 'Padding', 'same', 'Name', 'conv1')
    batchNormalizationLayer('Name', 'bn1')
    reluLayer('Name', 'relu1')
    maxPooling2dLayer(2, 'Stride', 2, 'Name', 'pool1')
    
    convolution2dLayer(3, 24, 'Padding', 'same', 'Name', 'conv2')
    batchNormalizationLayer('Name', 'bn2')
    reluLayer('Name', 'relu2')
    maxPooling2dLayer(2, 'Stride', 2, 'Name', 'pool2')
    
    convolution2dLayer(3, 48, 'Padding', 'same', 'Name', 'conv3')
    batchNormalizationLayer('Name', 'bn3')
    reluLayer('Name', 'relu3')
    maxPooling2dLayer(2, 'Stride', 2, 'Name', 'pool3')
    
    convolution2dLayer(3, 96, 'Padding', 'same', 'Name', 'conv4')
    batchNormalizationLayer('Name', 'bn4')
    reluLayer('Name', 'relu4')
    maxPooling2dLayer(2, 'Stride', 2, 'Name', 'pool4')
    
    fullyConnectedLayer(256, 'Name', 'fc1')
    reluLayer('Name', 'relu5')
    dropoutLayer(0.5, 'Name', 'dropout')
    
    fullyConnectedLayer(numClasses, 'Name', 'fc2')
    softmaxLayer('Name', 'softmax')
    classificationLayer('Name', 'output')
];

% prikaz arhitekture (bez GUI za batch mode)
lgraph = layerGraph(layers);
fig = figure('Visible', 'off');
plot(lgraph);
title('CNN/FCNN arhitektura');
saveas(fig, 'architecture_5a.png');
close(fig);
% analyzeNetwork(lgraph); % zakomentarisano za batch mode

% opcije za trening
options = trainingOptions('adam', ...
    'MaxEpochs', 15, ...
    'MiniBatchSize', 32, ...
    'Shuffle', 'every-epoch', ...
    'ValidationData', imdsVal, ...
    'ValidationFrequency', 50, ...
    'Plots', 'none', ...
    'Verbose', true);

% treniram mrezu i hvatam info za graf
disp('Pocinjem trening...');
[net, info] = trainNetwork(imdsTrain, layers, options);

% racunam broj parametara modela (nakon treninga kada su tezine inicijalizovane)
numParams = 0;
fprintf('\n========================================\n');
fprintf('ANALIZA BROJA PARAMETARA MODELA\n');
fprintf('========================================\n');
for i = 1:numel(net.Layers)
    layerParams = 0;
    if isprop(net.Layers(i), 'Weights')
        w = net.Layers(i).Weights;
        if ~isempty(w)
            layerParams = layerParams + numel(w);
        end
    end
    if isprop(net.Layers(i), 'Bias')
        b = net.Layers(i).Bias;
        if ~isempty(b)
            layerParams = layerParams + numel(b);
        end
    end
    if layerParams > 0
        fprintf('  %s: %d parametara\n', net.Layers(i).Name, layerParams);
    end
    numParams = numParams + layerParams;
end
fprintf('----------------------------------------\n');
fprintf('UKUPNO PARAMETARA: %d\n', numParams);
fprintf('========================================\n');

% GRAF TACNOSTI TOKOM OBUKE
fig = figure('Visible', 'off');
subplot(2,1,1);
plot(info.TrainingLoss, 'b-', 'LineWidth', 1.5);
hold on;
% pronalazimo gde su validacione tacke (nisu NaN)
valIter = find(~isnan(info.ValidationLoss));
valLoss = info.ValidationLoss(valIter);
if ~isempty(valLoss)
    plot(valIter, valLoss, 'r-o', 'LineWidth', 1.5, 'MarkerSize', 3);
end
xlabel('Iteracija');
ylabel('Loss');
legend('Training Loss', 'Validation Loss');
title('Loss tokom obuke');
grid on;

subplot(2,1,2);
plot(info.TrainingAccuracy, 'b-', 'LineWidth', 1.5);
hold on;
valIterAcc = find(~isnan(info.ValidationAccuracy));
valAcc = info.ValidationAccuracy(valIterAcc);
if ~isempty(valAcc)
    plot(valIterAcc, valAcc, 'r-o', 'LineWidth', 1.5, 'MarkerSize', 3);
end
xlabel('Iteracija');
ylabel('Tacnost (%)');
legend('Training Accuracy', 'Validation Accuracy');
title('Tacnost tokom obuke');
grid on;

sgtitle('Graf tacnosti i loss-a tokom obuke - CNN');
saveas(fig, 'training_progress_5a.png');
close(fig);
disp('Graf tacnosti sacuvan: training_progress_5a.png');

% prikaz filtera prvog conv sloja kao color slike
w = net.Layers(2).Weights;
w = rescale(w);
fig = figure('Visible', 'off');
montage(imresize(w, 10, 'nearest'));
title('Filteri prvog konvolucionog sloja');
saveas(fig, 'filters_5a.png');
close(fig);

% klasifikacija test skupa
yPred = classify(net, imdsTest);
yTrue = imdsTest.Labels;

% matrica konfuzije
fig = figure('Visible', 'off');
confusionchart(yTrue, yPred);
title('Matrica konfuzije');
saveas(fig, 'confusion_matrix_5a.png');
close(fig);

% tacnost
accuracy = mean(yPred == yTrue);
fprintf('\n========================================\n');
fprintf('REZULTATI NA TEST SKUPU\n');
fprintf('========================================\n');
fprintf('Test tacnost: %.2f%%\n', accuracy * 100);
fprintf('Broj test uzoraka: %d\n', numel(yTrue));
fprintf('Tacno klasifikovano: %d\n', sum(yPred == yTrue));
fprintf('Pogresno klasifikovano: %d\n', sum(yPred ~= yTrue));
fprintf('========================================\n');

% cuvam model
save('model_5a.mat', 'net', 'accuracy');
disp('Gotovo! Model sacuvan.');
