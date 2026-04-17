function [rewardPairs, lossPairs, rowOrder] = subjectPairings(subjectKey)
% Returns two 2x2 matrices of disjoint pairs covering 8 stimuli:
%   rewardPairs = [r1a r1b; r2a r2b]
%   lossPairs   = [l1a l1b; l2a l2b]
% The mapping is deterministic for a given subjectKey.
%
% rowOrder: a random 1x2 permutation to optionally swap which pair gets 80/20 vs 60/40.

    % --- make a deterministic seed from subjectKey ---
    if isstring(subjectKey) || ischar(subjectKey)
        seed = sum(double(char(subjectKey(:))));
    elseif isnumeric(subjectKey)
        seed = subjectKey;
    else
        seed = 0; % fallback
    end

    % Do not disturb global RNG state:
    st = rng;
    rng(seed, 'twister');

    p = randperm(8);           % random assignment of the 8 images
    rset = p(1:4);             % these 4 will be used in the Reward block
    lset = p(5:8);             % these 4 in the Loss block

    % Create a random perfect matching inside each set (two disjoint pairs):
    rp = rset(randperm(4));
    lp = lset(randperm(4));

    rewardPairs = [rp(1) rp(2); rp(3) rp(4)];
    lossPairs   = [lp(1) lp(2); lp(3) lp(4)];

    % Which of the two pairs gets 80/20 vs 60/40?
    rowOrder = randperm(2);    % e.g., [2 1] means swap assignments

    % restore rng
    rng(st);
end
