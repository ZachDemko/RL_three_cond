function [backKeys, nextKeys] = buildPromptSpaceRespMap(~, N)
KbName('UnifyKeyNames');
SP = KbName('space');

% No back navigation:
backKeys = repmat({[]}, 1, N);

% Only SPACE advances:
nextKeys = repmat({SP}, 1, N);
end
