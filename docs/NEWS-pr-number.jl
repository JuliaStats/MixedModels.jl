# Script to replace the placeholder [#PR] in the NEWS file with a reference to a pull request.
#
# usage: julia docs/NEWS-pr-number.jl PR_NUMBER BASE_REF [NEWS]
#
# In a stack of pull requests, a branch can contain entries of its parent whose placeholder
# has not yet been replaced there. These must not receive the number of the current PR:
# - if the base branch has the same line with a number, then that number is used
# - if the base branch or the merge base has the same line with the placeholder, then the
#   line is left alone

const PLACEHOLDER = "[#PR]"

function news_lines(ref, news)
    # the ./ makes git resolve the path relative to the working directory
    return split(read(`git show $(ref):./$(news)`, String), '\n')
end

function replace_placeholders(lines, number, base, mergebase)
    numbered = Dict(replace(l, r"\[#[0-9]+\]" => PLACEHOLDER) => l for l in base)
    inherited = Set(Iterators.flatten((base, mergebase)))
    return map(lines) do line
        occursin(PLACEHOLDER, line) || return line
        # a line may also contain references that were already numbered
        key = replace(line, r"\[#[0-9]+\]" => PLACEHOLDER)
        candidate = get(numbered, key, line)
        occursin(PLACEHOLDER, candidate) || return candidate
        line in inherited && return line
        return replace(line, PLACEHOLDER => "[#$(number)]")
    end
end

function main(args)
    number = parse(Int, args[1])
    baseref = args[2]
    news = get(args, 3, "NEWS.md")
    mergebase = readchomp(`git merge-base $(baseref) HEAD`)
    lines = replace_placeholders(
        split(read(news, String), '\n'),
        number,
        news_lines(baseref, news),
        news_lines(mergebase, news),
    )
    write(news, join(lines, '\n'))
    return nothing
end

main(ARGS)
