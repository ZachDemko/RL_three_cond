function T = buildBlockFromPairs(pairs, countPerPair, probsRow12, isLossContext)
% pairs:       n x 2 matrix of stimulus IDs (n=2 for AB/CD, or EF/GH)
% countPerPair: trials per pair (e.g., 48)
% probsRow12:  n x 2 matrix of per-stim probabilities for that pair/row
%   - Reward block (isLossContext=false): probs are p(Reward = 1), else 0
%   - Loss   block (isLossContext=true) : probs are p(Loss   = -1), else 0

    if nargin < 4, isLossContext = false; end
    nPairs = size(pairs,1);
    assert(nPairs >= 1, 'pairs must have 1 or more rows');
    assert(all(size(probsRow12) == [nPairs, 2]), 'probsRow12 must be nPairs x 2');

    % Build per-pair trials vvwith balanced left/right AND matched probabilities:
    stimPairs_all = [];
    probs_all     = [];

    for r = 1:nPairs
        basePair = pairs(r,:);        % [A B] for this row
        baseProb = probsRow12(r,:);   % [pA pB] for this row

        n = countPerPair;
        % decide which rows get swapped (half of them)
        swapMask = false(n,1);
        swapMask(randperm(n, floor(n/2))) = true;

        trials  = repmat(basePair, n, 1);
        pRow    = repmat(baseProb, n, 1);

        % flip columns where we swap sides
        trials(swapMask,:) = fliplr(trials(swapMask,:));
        pRow(swapMask,:)   = fliplr(pRow(swapMask,:));

        % randomize within this pair’s block (optional)
        ord = randperm(n);
        trials = trials(ord,:);
        pRow   = pRow(ord,:);

        stimPairs_all = [stimPairs_all; trials]; %#ok<AGROW>
        probs_all     = [probs_all;     pRow];   %#ok<AGROW>
    end

    % IMPORTANT: globally shuffle across pairs so you don’t get all of pair#1 first.
    ord = randperm(size(stimPairs_all,1));
    stimPairs_all = stimPairs_all(ord,:);
    probs_all     = probs_all(ord,:);

    % Draw outcomes per-stimulus for each trial, using the (now) side-matched probs:
    if ~isLossContext
        % Reward: 1 or 0
        stimReward = double(rand(size(stimPairs_all)) <= probs_all);
    else
        % Loss: -1 or 0
        isLoss = rand(size(stimPairs_all)) <= probs_all;
        stimReward = zeros(size(stimPairs_all));
        stimReward(isLoss) = -1;
    end

    % Pack table
    T = table();
    T.stimPairs      = stimPairs_all;
    T.pWin           = probs_all;     % (holds pLoss in loss blocks too—name kept for compat)
    T.stimReward     = stimReward;    % Reward: 1/0 ; Loss: -1/0
    T.respKey        = nan(size(stimPairs_all,1),1);
    T.RT             = nan(size(stimPairs_all,1),1);
    T.chosenStimID   = nan(size(stimPairs_all,1),1);
    T.chosenOutcome  = nan(size(stimPairs_all,1),1);
    T.isWin          = nan(size(stimPairs_all,1),1);
end
