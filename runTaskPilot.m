Screen('Preference', 'SkipSyncTests', 1); 

%% ===== Pilot knob =====
pilot = true;   % <- toggle only this

if pilot
    nPerPairTrain  = 5;    % per pair in REWARD and LOSS blocks (was 48)
    nMixedTotal    = 10;   % total trials you want in the MIXED block (split 50/50 below)
    testReps       = 1;    % 28 test trials (8C2 * 1)
else
    nPerPairTrain  = 48;   % Palminteri full
    nMixedTotal    = [];   % use full mixed (no downsampling)
    testReps       = 5;    % 5 stimulus pair trials
end

clearvars -except pilot nPerPairTrain nMixedTotal testReps

% === Participant ID===
%% --- Make sure PTB isn't grabbing the keyboard (from a prior crash) ---
try
    ListenChar(0);
    RestrictKeysForKbCheck([]);
    KbQueueRelease(-1);
    ShowCursor;
    sca;  % close any stray PTB window
catch
end

%% --- Participant ID prompt ---
dlgTitle = 'Participant';
prompt   = {'Enter participant ID:'};
default  = {''};                               % <-- no auto-populate
opts.Interpreter = 'none';
answer = inputdlg(prompt, dlgTitle, [1 40], default, opts);
if isempty(answer)
    error('Participant ID entry canceled.');
end

subjectID = regexprep(strtrim(answer{1}), '[^A-Za-z0-9_\-]', '');  % sanitize
if isempty(subjectID)
    subjectID = sprintf('anon_%s', datestr(now,'yyyymmdd_HHMMSS'));
end
subjectKey = subjectID;   % use this for pairings

%% Results folder next to this script (portable across machines)
scriptDir = fileparts(mfilename('fullpath'));
resultsDir = fullfile(scriptDir, 'results');    % or go up a level if needed
if ~exist(resultsDir,'dir'), mkdir(resultsDir); end
stamp   = datestr(now,'yyyymmdd_HHMMSS');
outFile = fullfile(resultsDir, sprintf('RL_results_%s_%s.mat', subjectID, stamp));


%% Set up Task
taskStruct = struct();
taskStruct.GAIN_TRIAL  =  1;
taskStruct.LOSS_TRIAL  = -1;
taskStruct.MAX_RT      =  5;
taskStruct.FB_DURATION       = 1.0;  % normal feedback
taskStruct.TOO_SLOW_DURATION = 3.0;  % too-slow screen
taskStruct.WAIT_UNTIL_RESPONSE = true;   % test & any no-band blocks can use this
% Cursor flash durations (s)
taskStruct.CURSOR_FLASH_TRAIN = 0.15;   % training
taskStruct.CURSOR_FLASH_TEST  = 0.50;   % test (longer)

% Colors (counterbalanced)
color_1 = [255, 255, 30];
color_2 = [ 50,  50,255];
if rand > 0.5
    taskStruct.GAIN_COLOR = color_1;
    taskStruct.LOSS_COLOR = color_2;
else
    taskStruct.GAIN_COLOR = color_2;
    taskStruct.LOSS_COLOR = color_1;
end

% lighter versions for the background/context band
lighten = @(rgb,f) round((1-f).*double(rgb) + f*255);  % mix toward white by factor f
taskStruct.CONTEXT_LIGHTEN = 0.60;
taskStruct.GAIN_COLOR_BG = lighten(taskStruct.GAIN_COLOR, taskStruct.CONTEXT_LIGHTEN);
taskStruct.LOSS_COLOR_BG = lighten(taskStruct.LOSS_COLOR, taskStruct.CONTEXT_LIGHTEN);

%% ====== Build the 4 training blocks + 1 test block ======
[rewardPairs, lossPairs, rowOrder] = subjectPairings(subjectKey);

% Reward / Loss probabilities
baseRewardProbs = [0.80 0.20; 0.65 0.35];    % p(REWARD) for the two reward pairs
baseLossProbs   = [0.80 0.20; 0.65 0.35];    % p(LOSS)   for the two loss   pairs
rewardProbs = baseRewardProbs(rowOrder, :);
lossProbs   = baseLossProbs(rowOrder, :);

pairingsMeta = struct( ...
    'reward',   rewardPairs, ...
    'loss',     lossPairs, ...
    'rowOrder', rowOrder);

probsMeta = struct( ...
    'reward', rewardProbs, ...
    'loss',   lossProbs);

% REWARD / LOSS training blocks
gainTrialsA = buildBlockFromPairs(rewardPairs, nPerPairTrain, rewardProbs, false);
gainTrialsA.trialType = repmat(taskStruct.GAIN_TRIAL, height(gainTrialsA), 1);
gainTrialsA.isTrain   = ones(height(gainTrialsA),1);

lossTrialsB = buildBlockFromPairs(lossPairs,   nPerPairTrain, lossProbs,   true);
lossTrialsB.trialType = repmat(taskStruct.LOSS_TRIAL, height(lossTrialsB), 1);
lossTrialsB.isTrain   = ones(height(lossTrialsB),1);

% MIXED base (same trials & probs as training)
mixedBase = [gainTrialsA; lossTrialsB];
mixedBase = mixedBase(randperm(height(mixedBase)), :);

% Split 50/50 into C1 and C2:
n = height(mixedBase);
cut = floor(n/2);
mixedC1 = mixedBase(1:cut,  :);   % WITH band/panels + feedback
mixedC2 = mixedBase(cut+1:end, :);% NO band/panels, BUT still feedback

% Flag both as training-style (count tokens / show outcome), but control visuals:
mixedC1.showFeedback    = ones(height(mixedC1),1);  % show feedback
mixedC1.showContextBand = ones(height(mixedC1),1);  % draw band
mixedC1.showPanels      = ones(height(mixedC1),1);  % draw outlined panels + ???

mixedC2.showFeedback    = ones(height(mixedC2),1);  % show feedback
mixedC2.showContextBand = zeros(height(mixedC2),1); % NO band
mixedC2.showPanels      = zeros(height(mixedC2),1); % NO panels (icons still drawn above)

% (Optional) keep isTrain=1 so they still time out / score tokens like training:
mixedC1.isTrain = ones(height(mixedC1),1);
mixedC2.isTrain = ones(height(mixedC2),1);

% Use all training pairs as source for test pairs
taskStruct.trainTrials = [gainTrialsA; lossTrialsB];

% TEST from ALL unordered pairs (Palminteri-style)
taskStruct.numTestPairReps = testReps;        % << pilot: 1 | full: 5
testTrials = buildTestTrialsAllPairs(taskStruct.trainTrials, taskStruct.numTestPairReps);
testTrials.isTrain = zeros(height(testTrials),1);  % no feedback/bands in showTrial
taskStruct.testTrials = testTrials;

% Reward-only block should match rewardProbs:
verify_block_rates(gainTrialsA, rewardPairs, rewardProbs, taskStruct.GAIN_TRIAL);

% Loss-only block should match lossProbs:
verify_block_rates(lossTrialsB, lossPairs,   lossProbs,   taskStruct.GAIN_TRIAL);

% Mixed WITH bands (C1): check Reward and Loss parts separately
verify_block_rates(mixedC1, rewardPairs, rewardProbs, taskStruct.GAIN_TRIAL);
verify_block_rates(mixedC1, lossPairs,   lossProbs,   taskStruct.GAIN_TRIAL);

% Mixed NO bands (C2): same deal
verify_block_rates(mixedC2, rewardPairs, rewardProbs, taskStruct.GAIN_TRIAL);
verify_block_rates(mixedC2, lossPairs,   lossProbs,   taskStruct.GAIN_TRIAL);

% (Optional) You can also call it on the test block, but test has no outcomes.

%% ====== IO ======
ioStruct = initIO();

%% ====== Block A: Reward-only ======
run_instructions(ioStruct, fullfile('.', 'images', 'instructions_train'), @buildInstRespMap);

tokenSum = 20;   % <<< CHANGED: start with 20 tokens
for tI = 1:height(gainTrialsA)
    trial = showTrial(taskStruct, ioStruct, gainTrialsA(tI,:));
    tokenSum = tokenSum + trial.tokenDelta;
    trial.tokenSumAfter = tokenSum;
    gainTrialsA = assignTrialRow(gainTrialsA, tI, trial);
end

%% ====== Block B: Loss-only ======
run_instructions(ioStruct, fullfile('.', 'images', 'instructions_loss'), @buildPromptSpaceRespMap);

for tI = 1:height(lossTrialsB)
    trial = showTrial(taskStruct, ioStruct, lossTrialsB(tI,:));
    tokenSum = tokenSum + trial.tokenDelta;
    trial.tokenSumAfter = tokenSum;
    lossTrialsB = assignTrialRow(lossTrialsB, tI, trial);
end

%% ====== Block C1: Mixed WITH context bands (training-style) ======
run_instructions(ioStruct, fullfile('.', 'images', 'instructions_mixed'), @buildPromptSpaceRespMap);

for tI = 1:height(mixedC1)
    trial = showTrial(taskStruct, ioStruct, mixedC1(tI,:));   % isTrain==1 => bands/feedback
    tokenSum = tokenSum + trial.tokenDelta;
    trial.tokenSumAfter = tokenSum;
    mixedC1 = assignTrialRow(mixedC1, tI, trial);
end

%% ====== Block C2: Mixed WITHOUT context bands (like test) ======
% (create a simple one-slide prompt folder if you want a custom screen)
run_instructions(ioStruct, fullfile('.', 'images', 'instructions_mixed_noband'), @buildPromptSpaceRespMap);

for tI = 1:height(mixedC2)
    trial = showTrial(taskStruct, ioStruct, mixedC2(tI,:));   % isTrain==0 => no band/feedback
    tokenSum = tokenSum + trial.tokenDelta;                   % still counts toward tokens
    trial.tokenSumAfter = tokenSum;
    mixedC2 = assignTrialRow(mixedC2, tI, trial);
end

%% ====== TEST (no token accumulation) ======
run_instructions(ioStruct, fullfile('.', 'images', 'instructions_test'), @buildInstTestRespMap);

for tI = 1:height(taskStruct.testTrials)
    trial = showTrial(taskStruct, ioStruct, taskStruct.testTrials(tI,:));
    taskStruct.testTrials = assignTrialRow(taskStruct.testTrials, tI, trial);
end

%% ====== Final token summary screen ======
showTokenSummary(ioStruct, tokenSum, 'Congratulations! You have finished the picture game.\n\nPlease do let the experimenter know. Great work!');

% Save
results = struct('subjectID', subjectID, ...
                 'gain', gainTrialsA, ...
                 'loss', lossTrialsB, ...
                 'mixed_withBands', mixedC1, ...
                 'mixed_noBands', mixedC2, ...
                 'test', taskStruct.testTrials, ...
                 'finalTokenSum', tokenSum, ...
                 'pairings', pairingsMeta, ...
                 'probs', probsMeta, ...
                 'params', taskStruct);

save(outFile, 'results', '-v7.3');
fprintf('Saved results to:\n  %s\n', outFile);

ListenChar(0);
ShowCursor();
sca;

%% ===== helpers =====
function T = assignTrialRow(T, i, trialRow)
% Assign row i of table T from either a table row or a struct.

    % Normalize to a one-row table
    if isstruct(trialRow)
        rowT = struct2table(trialRow, 'AsArray', true);
    else
        rowT = trialRow(1,:);  % ensure single row
    end

    % Add any missing variables to T (numeric NaN default is fine for our fields)
    missing = setdiff(rowT.Properties.VariableNames, T.Properties.VariableNames);
    for k = 1:numel(missing)
        T.(missing{k}) = nan(height(T),1);
    end

    % Assign aligned vars into row i
    vars = rowT.Properties.VariableNames;
    T(i, vars) = rowT(:, vars);
end

function showTokenSummary(ioStruct, tokenSum, header)
if nargin < 3, header = 'Session complete!'; end
KbName('UnifyKeyNames');

% Draw final screen
Screen('FillRect', ioStruct.wPtr, ioStruct.bgColor);
Screen('TextColor', ioStruct.wPtr, [0 0 0]);
msg = sprintf('%s\n\nFinal tokens: %d\n\nPress SPACE to finish the experiment.', header, tokenSum);
DrawFormattedText(ioStruct.wPtr, msg, 'center', 'center');
Screen('Flip', ioStruct.wPtr);

% Make sure no key is considered "held"
KbReleaseWait(-3);

% Allow only SPACE (pass a LIST of codes, not a mask)
spaceCode = KbName('space');           % numeric keycode
RestrictKeysForKbCheck(spaceCode);

% Wait for press + release of SPACE
KbWait(-3, 2);                         % wait for press
KbReleaseWait(-3);                     % wait for release

% Clear restriction
RestrictKeysForKbCheck([]);
end


%% ===== Verification helpers =====
function verify_block_rates(T, pairs, probs, gainCode)
% T: trial table with columns stimPairs (Nx2), stimReward (Nx2), trialType
% pairs: Px2 list of stimulus IDs (e.g., rewardPairs or lossPairs)
% probs: Px2 target probabilities for the corresponding pair rows
% gainCode: numeric code for GAIN trials (e.g., taskStruct.GAIN_TRIAL)

    isGainBlock = unique(T.trialType);
    % Determine which outcome value to count as "event"
    % For gain-context trials we count stimReward==1 ; for loss-context we count stimReward==-1
    for context = reshape(isGainBlock,1,[])
        if context == gainCode
            label = 'GAIN (p(reward==1))';
            wantVal = 1;
        else
            label = 'LOSS (p(loss==-1))';
            wantVal = -1;
        end
        TT = T(T.trialType==context, :);
        if isempty(TT), continue; end

        fprintf('\n-- %s --\n', label);
        for i = 1:size(pairs,1)
            a = pairs(i,1); b = pairs(i,2);

            % collect outcomes for stim a and b, regardless of left/right side
            va = [ TT.stimReward(TT.stimPairs(:,1)==a,1); ...
                   TT.stimReward(TT.stimPairs(:,2)==a,2) ];
            vb = [ TT.stimReward(TT.stimPairs(:,1)==b,1); ...
                   TT.stimReward(TT.stimPairs(:,2)==b,2) ];

            na = numel(va); nb = numel(vb);
            xa = sum(va==wantVal); xb = sum(vb==wantVal);
            pa = safe_div(xa,na);  pb = safe_div(xb,nb);

            [loA,hiA] = wilson_ci(xa,na,0.05);
            [loB,hiB] = wilson_ci(xb,nb,0.05);

            fprintf('Pair %d: stim %d  p=%.3f (%.2f–%.2f) vs exp %.2f  [n=%d]\n', ...
                    i, a, pa, loA, hiA, probs(i,1), na);
            fprintf('         stim %d  p=%.3f (%.2f–%.2f) vs exp %.2f  [n=%d]\n', ...
                    b, pb, loB, hiB, probs(i,2), nb);
        end
    end
end

function p = safe_div(x,n)
    if n==0, p = NaN; else, p = x/n; end
end

function [lo,hi] = wilson_ci(x,n,alpha)
% 95% Wilson CI (default alpha=0.05) without Statistics Toolbox
    if nargin<3, alpha = 0.05; end
    if n==0, lo=NaN; hi=NaN; return; end
    z = norminv(1 - alpha/2, 0, 1);   % uses core MATLAB
    p = x/n;
    denom = 1 + z^2/n;
    centre = (p + z^2/(2*n)) / denom;
    half   = z * sqrt( (p*(1-p) + z^2/(4*n)) / n ) / denom;
    lo = max(0, centre - half);
    hi = min(1, centre + half);
end
