NEW=postprocessed-results-global-piqa-nonparallel-reparsed
TMP=${CSR_WORK2}/tmp/prep-lmer-piqa-v13; mkdir -p $TMP $NEW
for f in shell/output-analysis/global-piqa-nonparallel/prep-lmer/*/*.sh; do
    sed "s#postprocessed-results-global-piqa-nonparallel/#$NEW/#g" $f > $TMP/$(basename $(dirname $f))-$(basename $f)
done
for f in $TMP/*.sh; do bash $f > ${f%.sh}.log 2>&1; done