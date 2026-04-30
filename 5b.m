% ucitavam dataset, alexnet trazi 227x227 slike
datasetPath = '../slikePrirode';
imds = imageDatastore(datasetPath, 'IncludeSubfolders', true, 'LabelSource', 'foldernames');
imds.ReadFcn = @(x) imresize(imread(x), [227 227]);

numClasses = numel(categories(imds.Labels));

% podela dataseta
[imdsTrain, imdsRest] = splitEachLabel(imds, 0.8, 'randomized');
[imdsVal, imdsTest] = splitEachLabel(imdsRest, 0.5, 'randomized');

% ucitavam alexnet - ako nema support package, koristi bez pretreniranih tezina
try
    net = alexnet;
    layers = net.Layers;
    disp('Ucitan pretreniran AlexNet (transfer learning)');
    usePretrainedWeights = true;
catch
    disp('UPOZORENJE: AlexNet support package nije instaliran!');
    disp('Koristim AlexNet arhitekturu BEZ pretreniranih tezina.');
    disp('Za pravi transfer learning, instalirajte support package iz Add-Ons.');
    layers = alexnet('Weights', 'none');  % ovo vraca niz slojeva direktno
    usePretrainedWeights = false;
end

% prikazujem originalne filtere prvog sloja (ako ima pretreniranih tezina)
if usePretrainedWeights
    w = layers(2).Weights;
    fig = figure('Visible', 'off');
    montage(rescale(w));
    title('AlexNet originalni filteri');
    saveas(fig, 'alexnet_orig_filters.png');
    close(fig);
else
    disp('Preskačem prikaz originalnih filtera (nema pretreniranih tezina)');
end

% modifikujem alexnet za moj broj klasa
% uklanjam poslednja 3 sloja i dodajem nove
lgraph = layerGraph(layers);
lgraph = removeLayers(lgraph, {'fc8', 'prob', 'output'});

newLayers = [
    fullyConnectedLayer(numClasses, 'Name', 'fc_new')
    softmaxLayer('Name', 'prob_new')
    classificationLayer('Name', 'output_new')
];

lgraph = addLayers(lgraph, newLayers);
lgraph = connectLayers(lgraph, 'drop7', 'fc_new');

% prikaz modifikovane arhitekture
fig = figure('Visible', 'off');
plot(lgraph);
title('Modifikovan AlexNet');
saveas(fig, 'architecture_5b.png');
close(fig);
% analyzeNetwork(lgraph); % zakomentarisano za batch mode

% opcije za transfer learning (manji learning rate ako su pretrenirne tezine)
if usePretrainedWeights
    lr = 0.0001;  % manji lr za fine-tuning
else
    lr = 0.001;   % veci lr jer treniramo od nule
end

options = trainingOptions('adam', ...
    'MaxEpochs', 10, ...
    'MiniBatchSize', 32, ...
    'InitialLearnRate', lr, ...
    'Shuffle', 'every-epoch', ...
    'ValidationData', imdsVal, ...
    'ValidationFrequency', 50, ...
    'Plots', 'none', ...
    'Verbose', true, ...
    'ExecutionEnvironment', 'gpu');

% fine-tuning
disp('Pocinjem fine-tuning AlexNet-a...');
[trainedNet, info] = trainNetwork(imdsTrain, lgraph, options);

% GRAF TACNOSTI TOKOM OBUKE
fig = figure('Visible', 'off');
subplot(2,1,1);
plot(info.TrainingLoss, 'b-', 'LineWidth', 1.5);
hold on;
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

sgtitle('Graf tacnosti i loss-a - AlexNet Transfer Learning');
saveas(fig, 'training_progress_5b.png');
close(fig);
disp('Graf tacnosti sacuvan: training_progress_5b.png');

% filteri nakon treninga
w = trainedNet.Layers(2).Weights;
fig = figure('Visible', 'off');
montage(rescale(w));
title('AlexNet filteri nakon fine-tuninga');
saveas(fig, 'filters_5b.png');
close(fig);

% test
yPred = classify(trainedNet, imdsTest);
yTrue = imdsTest.Labels;

fig = figure('Visible', 'off');
confusionchart(yTrue, yPred);
title('Matrica konfuzije - AlexNet');
saveas(fig, 'confusion_matrix_5b.png');
close(fig);

accuracy = mean(yPred == yTrue);
fprintf('\n========================================\n');
fprintf('REZULTATI NA TEST SKUPU - ALEXNET\n');
fprintf('========================================\n');
fprintf('Test tacnost: %.2f%%\n', accuracy * 100);
fprintf('Broj test uzoraka: %d\n', numel(yTrue));
fprintf('Tacno klasifikovano: %d\n', sum(yPred == yTrue));
fprintf('Pogresno klasifikovano: %d\n', sum(yPred ~= yTrue));
if usePretrainedWeights
    fprintf('Metod: Transfer Learning (pretreniran na ImageNet)\n');
else
    fprintf('Metod: Treniranje od nule (bez pretreniranih tezina)\n');
end
fprintf('========================================\n');

save('model_5b.mat', 'trainedNet', 'accuracy');
disp('Gotovo!');
