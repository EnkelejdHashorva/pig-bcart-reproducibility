args <- commandArgs(trailingOnly=TRUE)
stopifnot(length(args)==2)
df <- read.csv(args[1])
df <- subset(df, split==1 & lower==0.01)
pig <- subset(df, model=="PIG")
defaults <- subset(df, a==2 & b==1)
x <- subset(defaults, model=="PIG",select=c(leaf,factor_2))
nb <- subset(defaults, model=="NB",select=c(leaf,factor_2))
limits <- aggregate(factor_2 ~ leaf, data=pig, function(y) c(min=min(y), max=max(y)))
dat <- merge(merge(x,nb,by="leaf",suffixes=c("_pig","_nb")),limits,by="leaf")
dat <- dat[order(dat$factor_2_pig),]
stopifnot(nrow(dat)==34)
rank <- seq_len(nrow(dat))
pdf(args[2],width=6.5,height=3.3,family="Helvetica",useDingbats=FALSE)
par(mar=c(3.2,3.8,1.4,.7),mgp=c(1.9,.55,0),tcl=-.2,las=1)
plot(rank,dat$factor_2_pig,type="n",xlab="Leaves ordered by default PIG multiplier",
     ylab="Renewal multiplier",ylim=c(.8,max(dat$factor_2[,2])*1.08),
     bty="l",cex.lab=.86,cex.axis=.78)
abline(h=axTicks(2),col="grey91",lwd=.7)
segments(rank,dat$factor_2[,1],rank,dat$factor_2[,2],col="#9aadb1",lwd=2)
points(rank,dat$factor_2_pig,pch=16,col="#00645c",cex=.72)
points(rank,dat$factor_2_nb,pch=1,col="#7f3d0a",cex=.7)
legend("topleft",legend=c("PIG, five-prior range","PIG, default","NB, default"),
       col=c("#9aadb1","#00645c","#7f3d0a"),lwd=c(2,NA,NA),pch=c(NA,16,1),
       cex=.74,bty="n",pt.cex=.86)
dev.off()
